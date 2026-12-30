"""Adversarial QA tests for Phase 2-3 distillation, late fusion, calibration, and TS parity."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from eval.metrics import evaluate_binary_predictions
from training.calibration import sigmoid_np
from training.dataset import (
    METADATA_FEATURE_NAMES,
    NEUTRAL_DAYS_OPEN_LOG,
    compute_boilerplate_ratio,
    compute_urgent_language_score,
    detect_compensation,
    detect_free_email_domain,
    detect_remote,
    detect_repost_signal,
    extract_metadata_features,
    load_unified_splits,
    truncate_head_tail_token_ids,
)
from training.fusion import score_with_meta_model_py
from training.splits import assert_split_invariants

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "data" / "artifacts"
REPORTS_DIR = REPO_ROOT / "eval" / "reports"

STUDENT_FP32_DIR = ARTIFACTS_DIR / "student_fp32"
META_MODEL_PATH = ARTIFACTS_DIR / "meta_model.json"
TEACHER_LOGITS_PATH = ARTIFACTS_DIR / "teacher_logits.parquet"
STUDENT_LOGITS_PATH = ARTIFACTS_DIR / "student_logits.parquet"
STUDENT_NO_KD_LOGITS_PATH = ARTIFACTS_DIR / "student_no_kd_logits.parquet"

BASELINE_REPORT_PATH = REPORTS_DIR / "baseline.json"
TEACHER_REPORT_PATH = REPORTS_DIR / "teacher.json"
DISTILL_REPORT_PATH = REPORTS_DIR / "distillation.json"
EMSCAD_RELIABILITY_PNG = REPORTS_DIR / "student_emscad_reliability.png"
ATS_RELIABILITY_PNG = REPORTS_DIR / "student_ats_reliability.png"

ESBUILD_BIN = REPO_ROOT / "extension" / "node_modules" / ".bin" / "esbuild"
META_SCORER_TS = REPO_ROOT / "extension" / "src" / "meta_scorer.ts"


@pytest.fixture(scope="module")
def unified_splits() -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    return load_unified_splits(seed=42)


@pytest.fixture(scope="module")
def meta_model() -> dict[str, Any]:
    return json.loads(META_MODEL_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def distill_report() -> dict[str, Any]:
    return json.loads(DISTILL_REPORT_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def teacher_report() -> dict[str, Any]:
    return json.loads(TEACHER_REPORT_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def baseline_report() -> dict[str, Any]:
    return json.loads(BASELINE_REPORT_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def student_bundle() -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(str(STUDENT_FP32_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(STUDENT_FP32_DIR))
    model.eval()
    return tokenizer, model


def _align_logits(splits: dict[str, pd.DataFrame], parquet_path: Path) -> dict[str, np.ndarray]:
    ldf = pd.read_parquet(parquet_path)
    out: dict[str, np.ndarray] = {}
    for split_name in ("train", "cal", "test"):
        sub = ldf.loc[ldf["split"] == split_name].set_index("row_id")
        target_ids = splits[split_name]["row_id"]
        assert target_ids.isin(sub.index).all(), (
            f"Missing row_ids for {split_name} in {parquet_path}"
        )
        out[split_name] = sub.loc[target_ids, ["scam_logit", "ghost_logit"]].to_numpy(
            dtype=np.float64
        )
    return out


def _assert_metrics_close(
    recomputed: dict[str, Any], reported: dict[str, Any], tol: float = 1e-6, label: str = ""
) -> None:
    for key in ("pr_auc", "roc_auc", "macro_f1", "brier_score", "ece"):
        assert key in recomputed and key in reported, f"{label}: missing key {key}"
        assert math.isfinite(recomputed[key]) and math.isfinite(reported[key])
        assert abs(recomputed[key] - reported[key]) < tol, (
            f"{label}.{key} mismatch: recomputed={recomputed[key]:.10f} "
            f"reported={reported[key]:.10f} diff={abs(recomputed[key] - reported[key]):.3e}"
        )


def _run_ts_meta_scorer(
    spec: dict[str, Any], cases: list[dict[str, Any]]
) -> tuple[list[dict[str, float]], str]:
    """Execute actual extension/src/meta_scorer.ts via esbuild+node (read-only)."""
    if not ESBUILD_BIN.exists():
        pytest.fail(f"Expected esbuild at {ESBUILD_BIN} for cross-language TS parity check")

    js_bundle = subprocess.run(
        [
            str(ESBUILD_BIN),
            str(META_SCORER_TS),
            "--bundle",
            "--format=cjs",
            "--platform=node",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    driver = (
        "const mod = { exports: {} };\n"
        "const fn = new Function('exports', 'module', 'require', process.env.TS_BUNDLE);\n"
        "fn(mod.exports, mod, require);\n"
        "const { scoreWithMetaModel } = mod.exports;\n"
        "const payload = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
        "const results = payload.cases.map((c) => {\n"
        "  const out = scoreWithMetaModel(payload.spec, c.features, c.text_logits);\n"
        "  return {\n"
        "    scam_score: out.scamScore,\n"
        "    ghost_score: out.ghostScore,\n"
        "    overall_score: out.overallScore,\n"
        "  };\n"
        "});\n"
        "process.stdout.write(JSON.stringify(results));\n"
    )
    payload = json.dumps({"spec": spec, "cases": cases})
    proc = subprocess.run(
        ["node", "-e", driver],
        input=payload,
        env={"TS_BUNDLE": js_bundle, "PATH": "/usr/local/bin:/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout), "esbuild+node(extension/src/meta_scorer.ts)"


# ---------------------------------------------------------------------------
# 1. Zero Company Overlap & Baseline Split Parity
# ---------------------------------------------------------------------------


@pytest.mark.ml_invariant
def test_zero_company_overlap_and_baseline_split_parity(
    unified_splits: tuple[dict[str, pd.DataFrame], dict[str, Any]],
    baseline_report: dict[str, Any],
) -> None:
    splits, meta = unified_splits

    # Zero company overlap on combined splits
    assert_split_invariants(
        splits["train"], splits["cal"], splits["test"], company_col="company", time_col=None
    )

    # Zero company overlap per dataset (EMSCAD and ATS separately)
    for ds in ("emscad", "ats"):
        tr = splits["train"].loc[splits["train"]["dataset"] == ds]
        ca = splits["cal"].loc[splits["cal"]["dataset"] == ds]
        te = splits["test"].loc[splits["test"]["dataset"] == ds]
        assert_split_invariants(tr, ca, te, company_col="company", time_col=None)

    # Exact row count parity with baseline.json split reports
    expected_emscad = (12517, 2761, 2602)
    expected_ats = (16012, 3504, 3344)
    expected_combined = (28529, 6265, 5946)

    for ds, exp in (("emscad", expected_emscad), ("ats", expected_ats)):
        actual = tuple(int((splits[s]["dataset"] == ds).sum()) for s in ("train", "cal", "test"))
        assert actual == exp, f"{ds} counts mismatch: actual={actual}, expected={exp}"

    actual_combined = tuple(len(splits[s]) for s in ("train", "cal", "test"))
    assert actual_combined == expected_combined

    b_emscad = baseline_report["tasks"]["emscad"]["split_report"]
    b_ats = baseline_report["tasks"]["ats"]["split_report"]
    assert (b_emscad["n_train"], b_emscad["n_cal"], b_emscad["n_test"]) == expected_emscad
    assert (b_ats["n_train"], b_ats["n_cal"], b_ats["n_test"]) == expected_ats

    assert meta["split_invariants"]["emscad_zero_company_overlap"] is True
    assert meta["split_invariants"]["ats_zero_company_overlap"] is True
    assert meta["split_invariants"]["combined_zero_company_overlap"] is True
    assert meta["split_invariants"]["overlap_train_cal"] == 0
    assert meta["split_invariants"]["overlap_train_test"] == 0
    assert meta["split_invariants"]["overlap_cal_test"] == 0

    # Ensure no artificial source label prefix or days_open leakage in text column
    for split_name in ("train", "cal", "test"):
        df = splits[split_name]
        assert df["row_id"].nunique() == len(df)
        texts = df["text"].astype(str)
        titles = df["title"].fillna("").astype(str).str.strip()
        descs = df["description_text"].fillna("").astype(str).str.strip()
        expected_text = titles + "\n" + descs
        assert (texts == expected_text).all(), (
            f"{split_name}: text must be strictly title + \\n + desc"
        )

        starts_with_source = texts.str.lower().str.match(r"^(greenhouse|lever|ashby)\s*[:\-|]")
        assert int(starts_with_source.sum()) == 0, f"{split_name}: source prefix leaked into text"
        assert not texts.str.contains(r"\bdays_open\s*[:=]", case=False, regex=True).any()


# ---------------------------------------------------------------------------
# 2. Exact Feature & Truncation Parity with TypeScript Extension
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_feature_extractors_edge_cases() -> None:
    # Null / empty inputs
    assert compute_urgent_language_score("") == 0.0
    assert detect_free_email_domain("") == 0.0
    assert compute_boilerplate_ratio("") == 0.0
    assert compute_boilerplate_ratio("   \n\t  ") == 0.0
    assert detect_compensation("") is False
    assert detect_remote("") is False
    assert detect_repost_signal("") is False

    # Urgency cue saturation: 1->0.25, 2->0.5, 3->0.75, 4+->1.0
    assert compute_urgent_language_score("Apply immediately!") == 0.25
    assert compute_urgent_language_score("Apply immediately via Telegram.") == 0.5
    assert (
        compute_urgent_language_score("Apply immediately via Telegram. Wire transfer required.")
        == 0.75
    )
    assert (
        compute_urgent_language_score(
            "Urgently hiring! Apply immediately via Telegram. Wire transfer and processing fee."
        )
        == 1.0
    )
    assert (
        compute_urgent_language_score(
            "Act now! WhatsApp, Telegram, Western Union, Bitcoin, SSN, easy money."
        )
        == 1.0
    )

    # Free email vs corporate email
    assert detect_free_email_domain("Send resume to recruiter@gmail.com today") == 1.0
    assert detect_free_email_domain("Contact hr.team@protonmail.com") == 1.0
    assert detect_free_email_domain("Apply at careers@stripe.com") == 0.0
    assert detect_free_email_domain("No email here, just @gmail without domain") == 0.0

    # Boilerplate ratio: duplicate sentences + cue hits
    dup_sentence = "We are looking for a motivated individual to join our dynamic team today."
    dup_text = f"{dup_sentence}\n{dup_sentence}\nEqual opportunity employer."
    # 3 sentences >= 20 chars (1 duplicate) -> duplicateRatio = 1/3; 1 cue -> cueRatio = 0.2
    # round(((1/3) * 0.55 + 0.2 * 0.65) * 1000) / 1000 = round(313.333) / 1000 = 0.313
    assert compute_boilerplate_ratio(dup_text) == 0.313
    assert (
        compute_boilerplate_ratio(
            "Equal opportunity employer. Fast-paced environment. Wear many hats. "
            "Self-starter. Rockstar. Competitive salary and benefits. Evergreen talent pool."
        )
        == 0.65
    )

    # Compensation detection
    assert detect_compensation("Base salary: $120,000 - $160,000 per year") is True
    assert detect_compensation("Pay range 140k - 180k plus equity") is True
    assert detect_compensation("Compensation £65,000 - £85,000") is True
    assert detect_compensation("Competitive package, snacks in office") is False

    # Remote & repost detection
    assert detect_remote("Fully distributed role, work from home anywhere in the US") is True
    assert detect_remote("On-site in San Francisco office 5 days a week") is False
    assert detect_repost_signal("This job was reposted 3 days ago") is True
    assert detect_repost_signal("Fresh new requisition") is False

    # extract_metadata_features defaults (missing days_open -> 2.5, ats_missing -> 0.0)
    df = pd.DataFrame(
        [
            {
                "title": "Data Engineer",
                "company": "Acme Corp",
                "location": "New York, NY",
                "description_text": "Build ETL pipelines in Python and SQL.",
                "days_open": np.nan,
                "has_compensation": False,
                "remote": False,
                "repost_count": 0,
                "metadata": None,
            },
            {
                "title": "Remote Assistant (Reposted)",
                "company": "FastCash LLC",
                "location": "Remote",
                "description_text": "Urgently hiring! Contact boss@yahoo.com. $25/hr.",
                "days_open": 10.0,
                "has_compensation": False,
                "remote": False,
                "repost_count": 0,
                "metadata": {"has_company_logo": True},
            },
        ]
    )
    feats = extract_metadata_features(df)
    assert tuple(feats.columns) == METADATA_FEATURE_NAMES
    assert feats.loc[0, "days_open_log"] == NEUTRAL_DAYS_OPEN_LOG == 2.5
    assert feats.loc[0, "ats_missing"] == 0.0
    assert feats.loc[0, "has_compensation"] == 0.0
    assert feats.loc[0, "has_company_logo"] == 0.0
    assert feats.loc[0, "remote_flag"] == 0.0
    assert feats.loc[0, "repost_signal"] == 0.0

    assert math.isclose(feats.loc[1, "days_open_log"], math.log1p(10.0), rel_tol=1e-12)
    assert feats.loc[1, "ats_missing"] == 0.0
    assert feats.loc[1, "has_compensation"] == 1.0
    assert feats.loc[1, "has_company_logo"] == 1.0
    assert feats.loc[1, "remote_flag"] == 1.0
    assert feats.loc[1, "free_email_domain"] == 1.0
    assert feats.loc[1, "repost_signal"] == 1.0
    assert feats.loc[1, "urgent_language_score"] == 0.25


@pytest.mark.unit
def test_truncate_head_tail_token_ids_parity() -> None:
    cls_id, sep_id = 101, 102

    # Short sequence untouched
    short = [cls_id, 1, 2, 3, 4, sep_id]
    assert truncate_head_tail_token_ids(short, 512, 256, 256, cls_id, sep_id) == short

    # Exact max length untouched
    exact = [cls_id] + list(range(1000, 1510)) + [sep_id]
    assert len(exact) == 512
    assert truncate_head_tail_token_ids(exact, 512, 256, 256, cls_id, sep_id) == exact

    # Over-length: [CLS] + content[:255] + content[-255:] + [SEP], total 512
    content = list(range(2000, 3000))
    long_seq = [cls_id] + content + [sep_id]
    truncated = truncate_head_tail_token_ids(long_seq, 512, 256, 256, cls_id, sep_id)
    assert len(truncated) == 512
    assert truncated[0] == cls_id
    assert truncated[-1] == sep_id
    assert truncated == [cls_id] + content[:255] + content[-255:] + [sep_id]

    # Edge case: max_length <= 0
    assert truncate_head_tail_token_ids(long_seq, 0, 256, 256, cls_id, sep_id) == []


# ---------------------------------------------------------------------------
# 3. Saved Student Checkpoint (data/artifacts/student_fp32/)
# ---------------------------------------------------------------------------


@pytest.mark.ml_invariant
def test_student_fp32_checkpoint_loads_and_infers(student_bundle: tuple[Any, Any]) -> None:
    tokenizer, model = student_bundle

    n_params = sum(p.numel() for p in model.parameters())
    assert 20_000_000 <= n_params <= 25_000_000, f"Unexpected param count: {n_params}"

    id2label = {int(k): v for k, v in model.config.id2label.items()}
    assert id2label == {0: "scam", 1: "ghost"}, f"Unexpected id2label: {id2label}"

    long_text = "Software engineer building scalable cloud APIs. " * 220
    texts = [
        "Urgent hiring! Earn $500/day, wire transfer fee, contact boss@gmail.com via Telegram.",
        "Senior Backend Engineer\nBuild Python and PostgreSQL services. Salary: $160k-$190k.",
        long_text,
    ]
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id or 0

    encoded_list = [
        truncate_head_tail_token_ids(
            tokenizer.encode(t, add_special_tokens=True, truncation=False),
            max_length=512,
            head_tokens=256,
            tail_tokens=256,
            cls_token_id=cls_id,
            sep_token_id=sep_id,
        )
        for t in texts
    ]
    assert len(encoded_list[2]) == 512

    max_len = max(len(seq) for seq in encoded_list)
    input_ids = torch.full((len(texts), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(texts), max_len), dtype=torch.long)
    for i, seq in enumerate(encoded_list):
        input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        attention_mask[i, : len(seq)] = 1

    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

    assert tuple(logits.shape) == (3, 2)
    assert torch.isfinite(logits).all(), f"Non-finite logits: {logits}"


# ---------------------------------------------------------------------------
# 4. meta_model.json Schema & Numerical Contract
# ---------------------------------------------------------------------------


@pytest.mark.ml_invariant
def test_meta_model_schema_and_contract(
    meta_model: dict[str, Any], distill_report: dict[str, Any]
) -> None:
    required_top_keys = {
        "version",
        "model_name",
        "is_placeholder",
        "max_length",
        "head_tokens",
        "tail_tokens",
        "temperature",
        "scam_head",
        "ghost_head",
        "feature_stats",
        "thresholds",
    }
    assert required_top_keys.issubset(meta_model.keys())
    assert meta_model["is_placeholder"] is False
    assert meta_model["max_length"] == 512
    assert meta_model["head_tokens"] == 256
    assert meta_model["tail_tokens"] == 256

    for head in ("scam", "ghost"):
        temp = meta_model["temperature"][head]
        assert isinstance(temp, (int, float)) and math.isfinite(temp) and temp > 0.0

    for head_key, text_key in (
        ("scam_head", "text_scam_logit"),
        ("ghost_head", "text_ghost_logit"),
    ):
        head_spec = meta_model[head_key]
        assert isinstance(head_spec["intercept"], (int, float)) and math.isfinite(
            head_spec["intercept"]
        )
        assert head_spec["weights"][text_key] > 0.0
        assert math.isfinite(head_spec["platt_a"]) and head_spec["platt_a"] > 0.0
        assert math.isfinite(head_spec["platt_b"])
        for feat, w in head_spec["weights"].items():
            assert isinstance(w, (int, float)) and math.isfinite(w), f"{head_key}.{feat}={w}"

    # Documented non-negative runtime prior for days_open_log (neutralized during offline eval)
    assert meta_model["ghost_head"]["weights"]["days_open_log"] == pytest.approx(0.35)
    assert "days_open_log" in distill_report["prior_overrides"]
    assert distill_report["prior_overrides"]["days_open_log"]["weight"] == pytest.approx(0.35)

    # Sign constraints enforced on scam_head
    sw = meta_model["scam_head"]["weights"]
    assert sw["text_scam_logit"] >= 0.0
    assert sw["has_compensation"] <= 0.0
    assert sw["has_company_logo"] <= 0.0
    assert sw["urgent_language_score"] >= 0.0
    assert sw["free_email_domain"] >= 0.0

    # Non-degenerate feature_stats
    assert len(meta_model["feature_stats"]) > 0
    for feat, stat in meta_model["feature_stats"].items():
        assert math.isfinite(stat["mean"])
        assert math.isfinite(stat["std"]) and stat["std"] > 0.0, f"{feat} bad std: {stat['std']}"

    low = meta_model["thresholds"]["low"]
    high = meta_model["thresholds"]["high"]
    assert 0.0 < low < high < 1.0

    # Prior overrides & runtime ablation explicitly documented
    assert "prior_overrides" in distill_report and len(distill_report["prior_overrides"]) >= 1
    ablation = distill_report["runtime_ablation_with_days_open"]
    assert ablation["tautological_with_staleness_proxy"] is True
    assert ablation["exported_to_meta_model"] is False


# ---------------------------------------------------------------------------
# 5. Cross-Language Numerical Parity (< 1e-6) with extension/src/meta_scorer.ts
# ---------------------------------------------------------------------------


@pytest.mark.ml_invariant
def test_cross_language_meta_scorer_parity(meta_model: dict[str, Any]) -> None:
    base_feats = {
        "days_open_log": 2.5,
        "has_compensation": 1.0,
        "description_len_log": 8.0,
        "has_company_logo": 1.0,
        "remote_flag": 0.0,
        "urgent_language_score": 0.0,
        "free_email_domain": 0.0,
        "boilerplate_ratio": 0.05,
        "repost_signal": 0.0,
        "ats_missing": 0.0,
    }
    cases = [
        {"features": base_feats, "text_logits": {"scam": -3.0, "ghost": -2.5}},
        {"features": base_feats, "text_logits": {"scam": 0.0, "ghost": 0.0}},
        {"features": base_feats, "text_logits": {"scam": 4.5, "ghost": 6.0}},
        {
            "features": {
                **base_feats,
                "has_compensation": 0.0,
                "has_company_logo": 0.0,
                "remote_flag": 1.0,
                "urgent_language_score": 1.0,
                "free_email_domain": 1.0,
                "description_len_log": 5.2,
            },
            "text_logits": {"scam": 2.2, "ghost": -0.5},
        },
        {
            "features": {
                **base_feats,
                "repost_signal": 1.0,
                "ats_missing": 1.0,
                "boilerplate_ratio": 0.85,
                "has_compensation": 0.0,
            },
            "text_logits": {"scam": -1.2, "ghost": 1.7},
        },
        {
            "features": {**base_feats, "days_open_log": 6.0, "description_len_log": 9.8},
            "text_logits": {"scam": -12.0, "ghost": 15.0},
        },
        {
            "features": {**base_feats, "description_len_log": 0.0, "boilerplate_ratio": 0.0},
            "text_logits": {"scam": 0.5, "ghost": -0.5},
        },
        {
            "features": {**base_feats, "urgent_language_score": 0.5, "repost_signal": 1.0},
            "text_logits": {"scam": 1.3728148517938665, "ghost": 6.262959927750661},
        },
        {
            "features": {**base_feats, "ats_missing": 1.0, "remote_flag": 1.0},
            "text_logits": {"scam": -0.1, "ghost": 0.1},
        },
        {
            "features": {**base_feats, "boilerplate_ratio": 1.0, "free_email_domain": 1.0},
            "text_logits": {"scam": 30.0, "ghost": -30.0},
        },
    ]

    ts_results, method = _run_ts_meta_scorer(meta_model, cases)
    assert len(ts_results) == len(cases)

    max_diff = 0.0
    for idx, (case, ts_out) in enumerate(zip(cases, ts_results, strict=True)):
        py_out = score_with_meta_model_py(meta_model, case["features"], case["text_logits"])
        for key in ("scam_score", "ghost_score", "overall_score"):
            diff = abs(py_out[key] - ts_out[key])
            max_diff = max(max_diff, diff)
            assert diff < 1e-6, (
                f"[{method}] case {idx} {key}: py={py_out[key]:.12f} ts={ts_out[key]:.12f} "
                f"diff={diff:.3e}"
            )
    assert max_diff < 1e-6


# ---------------------------------------------------------------------------
# 6. Calibration & Anti-Fabrication Verification
# ---------------------------------------------------------------------------


@pytest.mark.ml_invariant
def test_logits_parquets_integrity_and_reliability_plots() -> None:
    for path in (TEACHER_LOGITS_PATH, STUDENT_LOGITS_PATH, STUDENT_NO_KD_LOGITS_PATH):
        assert path.exists(), f"Missing logits artifact: {path}"
        ldf = pd.read_parquet(path)
        assert len(ldf) == 40_740, f"{path.name}: expected 40,740 rows, got {len(ldf)}"
        assert ldf["row_id"].nunique() == 40_740
        for col in ("scam_logit", "ghost_logit"):
            vals = ldf[col].to_numpy(dtype=np.float64)
            assert np.isfinite(vals).all(), f"{path.name}: non-finite values in {col}"

    for png in (EMSCAD_RELIABILITY_PNG, ATS_RELIABILITY_PNG):
        assert png.exists(), f"Missing reliability plot: {png}"
        assert png.stat().st_size > 1_000, f"Suspiciously small PNG: {png}"


@pytest.mark.ml_invariant
def test_anti_fabrication_metrics_match_recomputed(
    unified_splits: tuple[dict[str, pd.DataFrame], dict[str, Any]],
    meta_model: dict[str, Any],
    distill_report: dict[str, Any],
    teacher_report: dict[str, Any],
) -> None:
    splits, _ = unified_splits
    test_df = splits["test"]
    feats_test = extract_metadata_features(test_df)

    emscad_mask = (test_df["dataset"] == "emscad").to_numpy()
    ats_mask = (test_df["dataset"] == "ats").to_numpy()
    y_scam_test = test_df.loc[emscad_mask, "y_scam"].to_numpy(dtype=np.int64)
    y_ghost_test = test_df.loc[ats_mask, "y_ghost"].to_numpy(dtype=np.int64)

    # Recompute student fused test metrics from student_logits.parquet + meta_model.json
    student_logits_test = _align_logits(splits, STUDENT_LOGITS_PATH)["test"]

    scam_probs = []
    for i in np.where(emscad_mask)[0]:
        out = score_with_meta_model_py(
            meta_model,
            feats_test.iloc[i].to_dict(),
            {"scam": float(student_logits_test[i, 0]), "ghost": float(student_logits_test[i, 1])},
        )
        scam_probs.append(out["scam_score"])
    scam_probs_arr = np.asarray(scam_probs, dtype=np.float64)

    # Neutralize days_open_log to train mean so offline days_open never leaks into metrics.
    feats_test_neutral = feats_test.copy()
    feats_test_neutral["days_open_log"] = meta_model["feature_stats"]["days_open_log"]["mean"]
    ghost_probs = []
    for i in np.where(ats_mask)[0]:
        out = score_with_meta_model_py(
            meta_model,
            feats_test_neutral.iloc[i].to_dict(),
            {"scam": float(student_logits_test[i, 0]), "ghost": float(student_logits_test[i, 1])},
        )
        ghost_probs.append(out["ghost_score"])
    ghost_probs_arr = np.asarray(ghost_probs, dtype=np.float64)

    fused_rep = distill_report["student_kd_late_fusion_calibrated"]["metrics_test"]
    _assert_metrics_close(
        evaluate_binary_predictions(y_scam_test, scam_probs_arr, 0.5),
        fused_rep["emscad"]["thr_05"],
        label="distillation.fused.emscad.thr_05",
    )
    _assert_metrics_close(
        evaluate_binary_predictions(y_ghost_test, ghost_probs_arr, 0.5),
        fused_rep["ats"]["thr_05"],
        label="distillation.fused.ats.thr_05",
    )

    # Monotonic calibration check: temperature/Platt never inverts ROC-AUC vs raw logits
    text_only_rep = distill_report["student_kd_text_only"]["metrics_test"]
    t_scam = meta_model["temperature"]["scam"]
    t_ghost = meta_model["temperature"]["ghost"]
    raw_scam_p = sigmoid_np(student_logits_test[emscad_mask, 0])
    temp_scam_p = sigmoid_np(student_logits_test[emscad_mask, 0] / t_scam)
    raw_ghost_p = sigmoid_np(student_logits_test[ats_mask, 1])
    temp_ghost_p = sigmoid_np(student_logits_test[ats_mask, 1] / t_ghost)

    m_scam_raw = evaluate_binary_predictions(y_scam_test, raw_scam_p, 0.5)
    m_scam_temp = evaluate_binary_predictions(y_scam_test, temp_scam_p, 0.5)
    m_ghost_raw = evaluate_binary_predictions(y_ghost_test, raw_ghost_p, 0.5)
    m_ghost_temp = evaluate_binary_predictions(y_ghost_test, temp_ghost_p, 0.5)

    assert abs(m_scam_temp["roc_auc"] - m_scam_raw["roc_auc"]) < 1e-9
    assert abs(m_ghost_temp["roc_auc"] - m_ghost_raw["roc_auc"]) < 1e-9

    _assert_metrics_close(
        m_scam_temp, text_only_rep["emscad"]["temp_scaled_thr_05"], label="student.temp.emscad"
    )
    _assert_metrics_close(
        m_ghost_temp, text_only_rep["ats"]["temp_scaled_thr_05"], label="student.temp.ats"
    )

    # Recompute teacher test metrics from teacher_logits.parquet
    teacher_logits_test = _align_logits(splits, TEACHER_LOGITS_PATH)["test"]
    tt_scam = teacher_report["temperature"]["scam"]
    tt_ghost = teacher_report["temperature"]["ghost"]
    assert tt_scam > 0.0 and tt_ghost > 0.0

    _assert_metrics_close(
        evaluate_binary_predictions(
            y_scam_test, sigmoid_np(teacher_logits_test[emscad_mask, 0]), 0.5
        ),
        teacher_report["metrics_test"]["emscad"]["raw_thr_05"],
        label="teacher.raw.emscad",
    )
    _assert_metrics_close(
        evaluate_binary_predictions(
            y_scam_test, sigmoid_np(teacher_logits_test[emscad_mask, 0] / tt_scam), 0.5
        ),
        teacher_report["metrics_test"]["emscad"]["temp_scaled_thr_05"],
        label="teacher.temp.emscad",
    )
    _assert_metrics_close(
        evaluate_binary_predictions(
            y_ghost_test, sigmoid_np(teacher_logits_test[ats_mask, 1]), 0.5
        ),
        teacher_report["metrics_test"]["ats"]["raw_thr_05"],
        label="teacher.raw.ats",
    )
    _assert_metrics_close(
        evaluate_binary_predictions(
            y_ghost_test, sigmoid_np(teacher_logits_test[ats_mask, 1] / tt_ghost), 0.5
        ),
        teacher_report["metrics_test"]["ats"]["temp_scaled_thr_05"],
        label="teacher.temp.ats",
    )


# ---------------------------------------------------------------------------
# 7. Monotonic Sanity Checks
# ---------------------------------------------------------------------------


@pytest.mark.ml_invariant
def test_monotonic_text_logit_and_ghost_metadata(meta_model: dict[str, Any]) -> None:
    neutral_feats = {
        "days_open_log": 2.5,
        "has_compensation": 1.0,
        "description_len_log": 8.0,
        "has_company_logo": 1.0,
        "remote_flag": 0.0,
        "urgent_language_score": 0.0,
        "free_email_domain": 0.0,
        "boilerplate_ratio": 0.05,
        "repost_signal": 0.0,
        "ats_missing": 0.0,
    }
    grid = [-6.0, -3.0, -1.0, 0.0, 1.0, 3.0, 6.0]

    scam_scores = [
        score_with_meta_model_py(meta_model, neutral_feats, {"scam": z, "ghost": 0.0})["scam_score"]
        for z in grid
    ]
    assert all(a < b for a, b in zip(scam_scores, scam_scores[1:], strict=False)), (
        f"scam_score not strictly increasing in text_scam_logit: {scam_scores}"
    )

    ghost_scores = [
        score_with_meta_model_py(meta_model, neutral_feats, {"scam": 0.0, "ghost": z})[
            "ghost_score"
        ]
        for z in grid
    ]
    assert all(a < b for a, b in zip(ghost_scores, ghost_scores[1:], strict=False)), (
        f"ghost_score not strictly increasing in text_ghost_logit: {ghost_scores}"
    )

    # Stale / reposted / missing-ATS vs clean active (neutral text logits)
    clean_active = {
        **neutral_feats,
        "repost_signal": 0.0,
        "ats_missing": 0.0,
        "boilerplate_ratio": 0.05,
        "has_compensation": 1.0,
    }
    stale_reposted_missing = {
        **neutral_feats,
        "repost_signal": 1.0,
        "ats_missing": 1.0,
        "boilerplate_ratio": 0.8,
        "has_compensation": 0.0,
    }
    s_clean = score_with_meta_model_py(meta_model, clean_active, {"scam": 0.0, "ghost": 0.0})
    s_stale = score_with_meta_model_py(
        meta_model, stale_reposted_missing, {"scam": 0.0, "ghost": 0.0}
    )
    assert s_stale["ghost_score"] > s_clean["ghost_score"], (
        f"Expected stale/reposted/missing-ATS ghost_score ({s_stale['ghost_score']:.4f}) "
        f"> clean ({s_clean['ghost_score']:.4f})"
    )


@pytest.mark.ml_invariant
def test_end_to_end_scam_vs_clean_fixture(
    student_bundle: tuple[Any, Any], meta_model: dict[str, Any]
) -> None:
    tokenizer, model = student_bundle

    scam_job = {
        "title": "URGENT Work From Home Data Entry Clerk - Earn $500/day",
        "company": "Global FastCash Recruiting",
        "location": "Remote",
        "description_text": (
            "Act now! No experience required. Guaranteed income of $500 per day. "
            "Apply immediately by messaging our manager on Telegram or WhatsApp. "
            "Send your SSN and bank details to fastcash.hr@gmail.com to cover the "
            "small upfront processing fee via wire transfer or Western Union."
        ),
        "days_open": np.nan,
        "has_compensation": False,
        "remote": True,
        "repost_count": 0,
        "metadata": None,
    }
    clean_job = {
        "title": "Senior Backend Software Engineer",
        "company": "Stripe",
        "location": "San Francisco, CA",
        "description_text": (
            "We are hiring a Senior Backend Software Engineer to design and operate "
            "high-throughput payment settlement services in Ruby, Go, and PostgreSQL. "
            "You will collaborate with product, security, and infrastructure engineers "
            "to deliver reliable APIs, author technical RFCs, mentor junior engineers, "
            "and maintain strict SLAs across distributed systems. "
            "Base salary: $185,000 - $225,000 per year plus equity and comprehensive benefits."
        ),
        "days_open": 5.0,
        "has_compensation": True,
        "remote": False,
        "repost_count": 0,
        "metadata": {"has_company_logo": True},
    }

    df = pd.DataFrame([scam_job, clean_job])
    feats_df = extract_metadata_features(df)

    texts = [
        f"{scam_job['title']}\n{scam_job['description_text']}",
        f"{clean_job['title']}\n{clean_job['description_text']}",
    ]
    encoded = [
        truncate_head_tail_token_ids(
            tokenizer.encode(t, add_special_tokens=True, truncation=False),
            max_length=512,
            head_tokens=256,
            tail_tokens=256,
            cls_token_id=tokenizer.cls_token_id,
            sep_token_id=tokenizer.sep_token_id,
        )
        for t in texts
    ]
    max_len = max(len(x) for x in encoded)
    pad_id = tokenizer.pad_token_id or 0
    input_ids = torch.full((2, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((2, max_len), dtype=torch.long)
    for i, seq in enumerate(encoded):
        input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        attention_mask[i, : len(seq)] = 1

    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.numpy()

    scam_out = score_with_meta_model_py(
        meta_model,
        feats_df.iloc[0].to_dict(),
        {"scam": float(logits[0, 0]), "ghost": float(logits[0, 1])},
    )
    clean_out = score_with_meta_model_py(
        meta_model,
        feats_df.iloc[1].to_dict(),
        {"scam": float(logits[1, 0]), "ghost": float(logits[1, 1])},
    )

    assert scam_out["scam_score"] > clean_out["scam_score"], (
        f"Expected scam fixture scam_score ({scam_out['scam_score']:.4f}, logits={logits[0]}) "
        f"> clean fixture ({clean_out['scam_score']:.4f}, logits={logits[1]})"
    )
