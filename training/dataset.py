"""Unified leakage-free dataset, JS-parity feature extractors, and dynamic batching."""

from __future__ import annotations

import math
import random
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from training.baseline import DEFAULT_ATS_PATH, DEFAULT_EMSCAD_PATH, derive_ats_ghost_proxy
from training.splits import assert_split_invariants, company_time_split_with_report

NEUTRAL_DAYS_OPEN_LOG = 2.5

METADATA_FEATURE_NAMES: tuple[str, ...] = (
    "days_open_log",
    "has_compensation",
    "description_len_log",
    "has_company_logo",
    "remote_flag",
    "urgent_language_score",
    "free_email_domain",
    "boilerplate_ratio",
    "repost_signal",
    "ats_missing",
)

# Exact mirrors of extension/src/extractors/features.ts (19 patterns)
URGENCY_SCAM_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\bwire\s+transfer\b",
        r"\bwestern\s+union\b",
        r"\btelegram\b",
        r"\bwhatsapp\b",
        r"\bprocessing\s+fee\b",
        r"\bregistration\s+fee\b",
        r"\bupfront\s+(?:fee|payment|deposit|cost)\b",
        r"\bguaranteed\s+(?:income|pay|earnings|profit)\b",
        r"\bno\s+experience\s+(?:required|needed|necessary)\b",
        r"\bapply\s+immediately\b",
        r"\burgent(?:ly)?\s+(?:hiring|need|opening)\b",
        r"\bearn\s+\$?\d{2,4}(?:,\d{3})?\s*(?:\/|\s+per\s+|\s+a\s+)(?:day|week)\b",
        r"\bcheck\s+cashing\b",
        r"\b(?:cashier'?s?\s+check|buy\s+gift\s+cards|mystery\s+shopper)\b",
        r"\b(?:crypto(?:currency)?|bitcoin|usdt)\b",
        r"\b(?:ssn|social\s+security\s+number|bank\s+(?:account\s+)?details|routing\s+number)\b",
        r"\b(?:quick|easy|fast)\s+(?:money|cash)\b",
        r"\bact\s+now\b",
        r"\blimited\s+spots?\s+(?:left|available)\b",
    )
)

FREE_EMAIL_DOMAIN_REGEX = re.compile(
    r"[a-z0-9._%+-]+@(?:gmail|yahoo|hotmail|outlook|protonmail|proton|icloud|aol|live|gmx)\.com\b",
    re.IGNORECASE,
)

# Exact mirrors of extension/src/extractors/features.ts (10 patterns)
BOILERPLATE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\bequal\s+opportunity\s+employer\b",
        r"\bfast-paced\s+environment\b",
        r"\bwear\s+many\s+hats\b",
        r"\bself-starter\b",
        r"\brockstar\b|\bninja\b|\bguru\b",
        r"\bcompetitive\s+(?:salary|compensation)\s+and\s+benefits\b",
        r"\bother\s+duties\s+as\s+assigned\b",
        r"\bpassionate\s+about\s+what\s+we\s+do\b",
        r"\bcontinuous\s+pipeline\b|\bevergreen\b|\btalent\s+pool\b",
        r"\bwe\s+accept\s+applications\s+on\s+an\s+ongoing\s+basis\b",
    )
)

# Exact mirrors of extension/src/extractors/utils.ts
COMPENSATION_REGEX = re.compile(
    r"(\$\s?\d{2,3}(?:,\d{3})?(?:\.\d{2})?\s*(?:[-–—to]+\s*\$?\s?\d{2,3}(?:,\d{3})?(?:\.\d{2})?)?\s*"
    r"(?:\/?\s*(?:yr|year|annually|annual|hr|hour|hourly|mo|month|k)\b)?"
    r"|\b\d{2,3}\s?k\s*(?:[-–—to]+\s*\$?\d{2,3}\s?k)\b"
    r"|(?:€|£)\s?\d{2,3}(?:,\d{3})?(?:\s*[-–—to]+\s*(?:€|£)?\s?\d{2,3}(?:,\d{3})?)?)",
    re.IGNORECASE,
)

SALARY_KEYWORDS_REGEX = re.compile(
    r"\b(?:base salary|compensation range|pay range|salary range|hourly rate|annual salary)"
    r"\s*[:\-]?\s*([^\n]{3,80})",
    re.IGNORECASE,
)

_COMP_FALLBACK_TOKEN_RE = re.compile(
    r"\d{3}|\b(?:k|hr|hour|yr|year|annual|mo|month)\b", re.IGNORECASE
)
_REMOTE_REGEX = re.compile(
    r"\b(?:remote|work from home|wfh|fully distributed|anywhere in the (?:us|world)|telecommute)\b",
    re.IGNORECASE,
)
_REPOST_REGEX = re.compile(r"\b(?:reposted|re-posted|relisted|re-listed)\b", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9\s]")


def _js_round(x: float) -> int:
    """Match JavaScript Math.round() for non-negative numbers."""
    return int(math.floor(x + 0.5))


def seed_everything(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, PyTorch CPU/CUDA/MPS."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device() -> torch.device:
    """Return best available device (MPS on Apple Silicon, else CUDA, else CPU)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def compute_urgent_language_score(text: str) -> float:
    """Exact Python mirror of extension/src/extractors/features.ts computeUrgentLanguageScore."""
    if not text:
        return 0.0
    hits = sum(1 for pattern in URGENCY_SCAM_PATTERNS if pattern.search(text))
    if hits == 0:
        return 0.0
    return min(1.0, _js_round((hits / 4.0) * 1000.0) / 1000.0)


def detect_free_email_domain(text: str) -> float:
    """Exact Python mirror of extension/src/extractors/features.ts detectFreeEmailDomain."""
    if not text:
        return 0.0
    return 1.0 if FREE_EMAIL_DOMAIN_REGEX.search(text) else 0.0


def compute_boilerplate_ratio(description: str) -> float:
    """Exact Python mirror of extension/src/extractors/features.ts computeBoilerplateRatio."""
    if not description or not description.strip():
        return 0.0

    raw_parts = _SENTENCE_SPLIT_RE.split(description)
    sentences: list[str] = []
    for part in raw_parts:
        cleaned = _NON_ALNUM_SPACE_RE.sub("", part.strip().lower())
        if len(cleaned) >= 20:
            sentences.append(cleaned)

    duplicate_ratio = 0.0
    if sentences:
        seen: set[str] = set()
        duplicates = 0
        for sentence in sentences:
            if sentence in seen:
                duplicates += 1
            else:
                seen.add(sentence)
        duplicate_ratio = duplicates / len(sentences)

    cue_hits = sum(1 for pattern in BOILERPLATE_PATTERNS if pattern.search(description))
    cue_ratio = min(1.0, cue_hits / 5.0)
    return min(1.0, _js_round((duplicate_ratio * 0.55 + cue_ratio * 0.65) * 1000.0) / 1000.0)


def detect_compensation(text: str) -> bool:
    """Exact Python mirror of extension/src/extractors/utils.ts detectCompensation."""
    if not text:
        return False
    kw_match = SALARY_KEYWORDS_REGEX.search(text)
    if kw_match and kw_match.group(1):
        if COMPENSATION_REGEX.search(kw_match.group(1)):
            return True
    direct_match = COMPENSATION_REGEX.search(text)
    if direct_match and direct_match.group(0):
        matched = direct_match.group(0).strip()
        if _COMP_FALLBACK_TOKEN_RE.search(matched):
            return True
    return False


def detect_remote(text: str) -> bool:
    """Exact Python mirror of extension/src/extractors/utils.ts detectRemote."""
    if not text:
        return False
    return bool(_REMOTE_REGEX.search(text))


def detect_repost_signal(text: str) -> bool:
    """Exact Python mirror of extension/src/extractors/utils.ts detectRepostSignal."""
    if not text:
        return False
    return bool(_REPOST_REGEX.search(text))


def _is_true_flag(val: Any) -> bool:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return False
    if pd.isna(val):
        return False
    return bool(val)


def extract_metadata_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract the exact 10 extension-aligned metadata features for a DataFrame."""
    n = len(df)
    titles = df["title"].fillna("").astype(str).tolist() if "title" in df.columns else [""] * n
    companies = (
        df["company"].fillna("").astype(str).tolist() if "company" in df.columns else [""] * n
    )
    locations = (
        df["location"].fillna("").astype(str).tolist() if "location" in df.columns else [""] * n
    )
    descs = (
        df["description_text"].fillna("").astype(str).tolist()
        if "description_text" in df.columns
        else [""] * n
    )
    has_comp_col = (
        df["has_compensation"].tolist() if "has_compensation" in df.columns else [False] * n
    )
    remote_col = df["remote"].tolist() if "remote" in df.columns else [False] * n
    metadata_col = df["metadata"].tolist() if "metadata" in df.columns else [None] * n
    days_open_col = df["days_open"].tolist() if "days_open" in df.columns else [float("nan")] * n
    repost_count_col = df["repost_count"].tolist() if "repost_count" in df.columns else [0] * n

    rows: list[dict[str, float]] = []
    for i in range(n):
        title = titles[i]
        company = companies[i]
        location = locations[i]
        desc = descs[i]
        combined_text = f"{title}\n{company}\n{location}\n{desc}"

        raw_days = days_open_col[i]
        days_open_log = NEUTRAL_DAYS_OPEN_LOG
        if raw_days is not None and not pd.isna(raw_days):
            try:
                f_days = float(raw_days)
                if math.isfinite(f_days) and f_days >= 0.0:
                    days_open_log = math.log1p(f_days)
            except (TypeError, ValueError):
                days_open_log = NEUTRAL_DAYS_OPEN_LOG

        has_comp = _is_true_flag(has_comp_col[i]) or detect_compensation(desc)

        meta_obj = metadata_col[i]
        has_logo = (
            1.0
            if isinstance(meta_obj, dict) and _is_true_flag(meta_obj.get("has_company_logo"))
            else 0.0
        )

        remote_flag = (
            1.0
            if (_is_true_flag(remote_col[i]) or detect_remote(f"{location} {title} {desc}"))
            else 0.0
        )

        repost_cnt = 0.0
        raw_repost = repost_count_col[i]
        if raw_repost is not None and not pd.isna(raw_repost):
            try:
                repost_cnt = float(raw_repost)
            except (TypeError, ValueError):
                repost_cnt = 0.0
        repost_signal = 1.0 if (repost_cnt > 0 or detect_repost_signal(combined_text)) else 0.0

        rows.append(
            {
                "days_open_log": days_open_log,
                "has_compensation": 1.0 if has_comp else 0.0,
                "description_len_log": math.log1p(max(0, len(desc))),
                "has_company_logo": has_logo,
                "remote_flag": remote_flag,
                "urgent_language_score": compute_urgent_language_score(combined_text),
                "free_email_domain": detect_free_email_domain(combined_text),
                "boilerplate_ratio": compute_boilerplate_ratio(desc),
                "repost_signal": repost_signal,
                "ats_missing": 0.0,
            }
        )

    return pd.DataFrame(rows, index=df.index, columns=list(METADATA_FEATURE_NAMES))


def truncate_head_tail_token_ids(
    ids: list[int],
    max_length: int = 512,
    head_tokens: int = 256,
    tail_tokens: int = 256,
    cls_token_id: int | None = None,
    sep_token_id: int | None = None,
) -> list[int]:
    """Line-by-line Python mirror of extension/src/extractors/utils.ts truncateHeadTailTokenIds."""
    if max_length <= 0:
        return []
    if len(ids) <= max_length:
        return list(ids)

    has_cls = cls_token_id is not None and ids[0] == cls_token_id
    has_sep = sep_token_id is not None and ids[-1] == sep_token_id

    first = [ids[0]] if has_cls else []
    last = [ids[-1]] if has_sep else []
    content_start = 1 if has_cls else 0
    content_end = len(ids) - 1 if has_sep else len(ids)
    content = ids[content_start:content_end]

    budget = max(0, max_length - len(first) - len(last))
    if len(content) <= budget:
        return first + content + last

    keep_head = min(head_tokens, budget)
    keep_tail = min(tail_tokens, budget - keep_head)

    if head_tokens + tail_tokens > budget and budget > 0:
        keep_head = math.floor((budget * head_tokens) / (head_tokens + tail_tokens))
        keep_tail = budget - keep_head

    total_head = min(len(content), keep_head)
    total_tail = min(len(content) - total_head, keep_tail)

    head_slice = content[:total_head]
    tail_slice = content[len(content) - total_tail :] if total_tail > 0 else []
    return first + head_slice + tail_slice + last


def _build_clean_text(df: pd.DataFrame) -> pd.Series:
    """Build text strictly from title + description_text (no source, dates, days_open, or IDs)."""
    titles = df["title"].fillna("").astype(str).str.strip()
    descs = df["description_text"].fillna("").astype(str).str.strip()
    return titles + "\n" + descs


def _normalize_emscad_part(df: pd.DataFrame) -> pd.DataFrame:
    orig_ids = df["id"].astype(str) if "id" in df.columns else df.index.astype(str)
    out = pd.DataFrame(
        {
            "row_id": "emscad:" + orig_ids,
            "dataset": "emscad",
            "company": df["company"].astype(str),
            "source": df["source"].fillna("emscad").astype(str),
            "title": df["title"].fillna("").astype(str),
            "description_text": df["description_text"].fillna("").astype(str),
            "location": df["location"].fillna("").astype(str) if "location" in df.columns else "",
            "text": _build_clean_text(df),
            "y_scam": pd.to_numeric(df["label_scam"], errors="coerce").astype(np.float64),
            "y_ghost": np.nan,
            "mask_scam": 1.0,
            "mask_ghost": 0.0,
            "days_open": np.nan,
            "has_compensation": df["has_compensation"]
            if "has_compensation" in df.columns
            else False,
            "remote": df["remote"] if "remote" in df.columns else False,
            "repost_count": 0,
            "metadata": df["metadata"] if "metadata" in df.columns else None,
        },
        index=df.index,
    )
    return out.reset_index(drop=True)


def _normalize_ats_part(df: pd.DataFrame) -> pd.DataFrame:
    orig_ids = df["id"].astype(str) if "id" in df.columns else df.index.astype(str)
    out = pd.DataFrame(
        {
            "row_id": "ats:" + orig_ids,
            "dataset": "ats",
            "company": df["company"].astype(str),
            "source": df["source"].fillna("unknown").astype(str),
            "title": df["title"].fillna("").astype(str),
            "description_text": df["description_text"].fillna("").astype(str),
            "location": df["location"].fillna("").astype(str) if "location" in df.columns else "",
            "text": _build_clean_text(df),
            "y_scam": np.nan,
            "y_ghost": pd.to_numeric(df["label_ghost_proxy"], errors="coerce").astype(np.float64),
            "mask_scam": 0.0,
            "mask_ghost": 1.0,
            "days_open": pd.to_numeric(df["days_open"], errors="coerce").astype(np.float64)
            if "days_open" in df.columns
            else np.nan,
            "has_compensation": df["has_compensation"]
            if "has_compensation" in df.columns
            else False,
            "remote": df["remote"] if "remote" in df.columns else False,
            "repost_count": df["repost_count"] if "repost_count" in df.columns else 0,
            "metadata": None,
        },
        index=df.index,
    )
    return out.reset_index(drop=True)


def load_unified_splits(
    emscad_path: str | Path = DEFAULT_EMSCAD_PATH,
    ats_path: str | Path = DEFAULT_ATS_PATH,
    seed: int = 42,
    days_open_threshold: int = 90,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Load EMSCAD & ATS with baseline-identical company-grouped splits and zero leakage."""
    emscad_df = pd.read_parquet(emscad_path)
    e_train, e_cal, e_test, e_report = company_time_split_with_report(
        emscad_df,
        company_col="company",
        time_col="posted_at",
        fallback_time_col=None,
        allow_no_timestamp=True,
        seed=seed,
    )
    assert_split_invariants(e_train, e_cal, e_test, company_col="company", time_col=None)

    ats_df = pd.read_parquet(ats_path)
    labels, proxy_info = derive_ats_ghost_proxy(ats_df, days_open_threshold=days_open_threshold)
    ats_work = ats_df.copy()
    ats_work["label_ghost_proxy"] = labels
    ats_work = ats_work.loc[ats_work["label_ghost_proxy"].notna()].copy()
    ats_work["label_ghost_proxy"] = ats_work["label_ghost_proxy"].astype(int)

    # Match training/baseline.py single-snapshot detection identically
    is_single_snapshot = True
    if (
        "n_snapshots_seen" in ats_work.columns
        and pd.to_numeric(ats_work["n_snapshots_seen"], errors="coerce").max() > 1
    ):
        is_single_snapshot = False
    elif "last_seen" in ats_work.columns:
        last_seen_ts = pd.to_datetime(ats_work["last_seen"], utc=True, errors="coerce").dropna()
        if not last_seen_ts.empty and (last_seen_ts.max() - last_seen_ts.min()).days >= 1:
            is_single_snapshot = False

    if is_single_snapshot:
        split_input = ats_work.copy()
        split_input["_no_ts_single_snapshot"] = pd.NaT
        a_train, a_cal, a_test, a_report = company_time_split_with_report(
            split_input,
            company_col="company",
            time_col="_no_ts_single_snapshot",
            fallback_time_col=None,
            allow_no_timestamp=True,
            seed=seed,
        )
        a_train = a_train.drop(columns=["_no_ts_single_snapshot"])
        a_cal = a_cal.drop(columns=["_no_ts_single_snapshot"])
        a_test = a_test.drop(columns=["_no_ts_single_snapshot"])
    else:
        time_col = "last_seen" if "last_seen" in ats_work.columns else "posted_at"
        fallback_col = "fetched_at" if "fetched_at" in ats_work.columns else None
        a_train, a_cal, a_test, a_report = company_time_split_with_report(
            ats_work,
            company_col="company",
            time_col=time_col,
            fallback_time_col=fallback_col,
            allow_no_timestamp=False,
            seed=seed,
        )
    assert_split_invariants(a_train, a_cal, a_test, company_col="company", time_col=None)

    splits: dict[str, pd.DataFrame] = {}
    for split_name, e_part, a_part in (
        ("train", e_train, a_train),
        ("cal", e_cal, a_cal),
        ("test", e_test, a_test),
    ):
        combined = pd.concat(
            [_normalize_emscad_part(e_part), _normalize_ats_part(a_part)],
            ignore_index=True,
        )
        if combined["row_id"].nunique() != len(combined):
            raise AssertionError(f"Duplicate row_id detected in split {split_name!r}")
        splits[split_name] = combined

    # Assert zero company overlap on the combined splits as well.
    assert_split_invariants(
        splits["train"], splits["cal"], splits["test"], company_col="company", time_col=None
    )

    def _company_overlap(a: pd.DataFrame, b: pd.DataFrame) -> int:
        sa = set(a["company"].astype("string").str.strip().str.lower().dropna())
        sb = set(b["company"].astype("string").str.strip().str.lower().dropna())
        return len(sa & sb)

    meta: dict[str, Any] = {
        "seed": seed,
        "days_open_threshold": days_open_threshold,
        "is_single_snapshot": is_single_snapshot,
        "emscad_split_report": asdict(e_report),
        "ats_split_report": asdict(a_report),
        "ats_proxy_info": proxy_info,
        "combined_counts": {k: int(len(v)) for k, v in splits.items()},
        "split_invariants": {
            "emscad_zero_company_overlap": True,
            "ats_zero_company_overlap": True,
            "combined_zero_company_overlap": True,
            "overlap_train_cal": _company_overlap(splits["train"], splits["cal"]),
            "overlap_train_test": _company_overlap(splits["train"], splits["test"]),
            "overlap_cal_test": _company_overlap(splits["cal"], splits["test"]),
        },
    }
    return splits, meta


def pretokenize_head_tail(
    texts: list[str],
    tokenizer: Any,
    *,
    max_length: int = 512,
    head_tokens: int = 256,
    tail_tokens: int = 256,
    batch_size: int = 1024,
) -> list[list[int]]:
    """Fast batched tokenization followed by exact extension-aligned head+tail truncation."""
    cls_id: int | None = getattr(tokenizer, "cls_token_id", None)
    if cls_id is None:
        cls_id = getattr(tokenizer, "bos_token_id", None)
    sep_id: int | None = getattr(tokenizer, "sep_token_id", None)
    if sep_id is None:
        sep_id = getattr(tokenizer, "eos_token_id", None)

    all_ids: list[list[int]] = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        encoded = tokenizer(
            chunk,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_attention_mask=False,
        )
        for ids in encoded["input_ids"]:
            all_ids.append(
                truncate_head_tail_token_ids(
                    ids,
                    max_length=max_length,
                    head_tokens=head_tokens,
                    tail_tokens=tail_tokens,
                    cls_token_id=cls_id,
                    sep_token_id=sep_id,
                )
            )
    return all_ids


class MultiTaskJobDataset(Dataset[dict[str, Any]]):
    """Pre-tokenized multi-task dataset supporting optional teacher soft logits."""

    def __init__(
        self,
        input_ids: list[list[int]],
        y_scam: np.ndarray,
        y_ghost: np.ndarray,
        mask_scam: np.ndarray,
        mask_ghost: np.ndarray,
        teacher_logits: np.ndarray | None = None,
    ) -> None:
        self.input_ids = input_ids
        self.y_scam = np.nan_to_num(y_scam, nan=0.0).astype(np.float32)
        self.y_ghost = np.nan_to_num(y_ghost, nan=0.0).astype(np.float32)
        self.mask_scam = mask_scam.astype(np.float32)
        self.mask_ghost = mask_ghost.astype(np.float32)
        self.teacher_logits = (
            teacher_logits.astype(np.float32) if teacher_logits is not None else None
        )

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {
            "input_ids": self.input_ids[idx],
            "y_scam": self.y_scam[idx],
            "y_ghost": self.y_ghost[idx],
            "mask_scam": self.mask_scam[idx],
            "mask_ghost": self.mask_ghost[idx],
        }
        if self.teacher_logits is not None:
            item["teacher_logits"] = self.teacher_logits[idx]
        return item


def make_dynamic_collate_fn(pad_token_id: int) -> Any:
    """Pad each batch dynamically to batch max length (rounded up to multiple of 8)."""

    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        # Pad to multiple of 8 for better tensor/MPS kernel efficiency
        if max_len % 8 != 0:
            max_len = ((max_len // 8) + 1) * 8

        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        y_scam = torch.empty(bsz, dtype=torch.float32)
        y_ghost = torch.empty(bsz, dtype=torch.float32)
        mask_scam = torch.empty(bsz, dtype=torch.float32)
        mask_ghost = torch.empty(bsz, dtype=torch.float32)

        for i, item in enumerate(batch):
            seq = item["input_ids"]
            seq_len = len(seq)
            input_ids[i, :seq_len] = torch.tensor(seq, dtype=torch.long)
            attention_mask[i, :seq_len] = 1
            y_scam[i] = float(item["y_scam"])
            y_ghost[i] = float(item["y_ghost"])
            mask_scam[i] = float(item["mask_scam"])
            mask_ghost[i] = float(item["mask_ghost"])

        out: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "y_scam": y_scam,
            "y_ghost": y_ghost,
            "mask_scam": mask_scam,
            "mask_ghost": mask_ghost,
        }
        if "teacher_logits" in batch[0]:
            out["teacher_logits"] = torch.tensor(
                np.stack([x["teacher_logits"] for x in batch]), dtype=torch.float32
            )
        return out

    return collate
