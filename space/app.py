"""Gradio Hugging Face Space app for Ghost-Job & Scam Posting Detector."""

from __future__ import annotations

import html
from collections.abc import Callable
from typing import Any

try:
    from .ats_fetch import FetchedPosting, fetch_ats_posting, parse_ats_url
    from .benchmarks import load_benchmark_summary
    from .scorer import GhostJobScorer
except ImportError:
    from ats_fetch import FetchedPosting, fetch_ats_posting, parse_ats_url
    from benchmarks import load_benchmark_summary
    from scorer import GhostJobScorer

EXAMPLES: list[dict[str, Any]] = [
    {
        "name": "Fresh Legit Role",
        "url": "",
        "title": "Senior Backend Engineer (Payments Platform)",
        "company": "Northstar Ledger",
        "location": "San Francisco, CA (Hybrid)",
        "description": (
            "Join the core ledger team maintaining our PostgreSQL, Go, and Kafka settlement "
            "pipeline handling 12k transactions/sec. In your first 90 days you will redesign "
            "idempotency keys for ACH retries, add OpenTelemetry tracing to our reconciliation "
            "worker, and pair with two staff engineers on multi-region failover drills.\n\n"
            "Requirements:\n"
            "- 5+ years building distributed services in Go, Rust, or Python\n"
            "- Production experience with PostgreSQL query tuning and Kafka consumer groups\n"
            "- Clear written design docs and pragmatic code review habits\n\n"
            "Compensation: $165,000 - $195,000 base salary plus equity and 401(k) match."
        ),
        "days_open": 3,
        "reposted": False,
        "has_compensation": True,
        "has_company_logo": True,
    },
    {
        "name": "Stale Evergreen Ghost Req",
        "url": "",
        "title": "Software Engineer - General Pipeline",
        "company": "Acme Global Holdings",
        "location": "United States",
        "description": (
            "We accept applications on an ongoing basis for our continuous pipeline and "
            "evergreen talent pool. We are looking for a rockstar self-starter who thrives "
            "in a fast-paced environment and can wear many hats.\n"
            "We are passionate about what we do and offer a competitive salary and benefits.\n"
            "We are passionate about what we do and offer a competitive salary and benefits.\n"
            "Other duties as assigned. Equal opportunity employer. Note: this posting was "
            "reposted to keep our general engineering pipeline open for future quarters."
        ),
        "days_open": 185,
        "reposted": True,
        "has_compensation": False,
        "has_company_logo": True,
    },
    {
        "name": "Classic Employment Scam",
        "url": "",
        "title": "Urgently Hiring: Remote Data Entry Clerk — Earn $900/day",
        "company": "QuickCash Staffing",
        "location": "Remote — Anywhere",
        "description": (
            "Urgently hiring! No experience required. Guaranteed income, earn $900/day "
            "working 2 hours from home! Act now — limited spots left.\n"
            "Message our hiring manager on Telegram or WhatsApp immediately and send your "
            "resume to quickhire.hr2026@gmail.com.\n"
            "Applicants must pay a small refundable upfront fee for equipment shipping via "
            "wire transfer before starting."
        ),
        "days_open": 1,
        "reposted": False,
        "has_compensation": False,
        "has_company_logo": False,
    },
]

_TIER_STYLES: dict[str, tuple[str, str, str]] = {
    "low": ("#0f5132", "#d1e7dd", "LOW RISK"),
    "medium": ("#664d03", "#fff3cd", "MEDIUM RISK"),
    "high": ("#842029", "#f8d7da", "HIGH RISK"),
}


def _render_badge(tier: str, overall_score: float, notice: str | None = None) -> str:
    fg, bg, label = _TIER_STYLES.get(tier, ("#334155", "#e2e8f0", tier.upper()))
    pct = f"{overall_score * 100:.1f}%"
    notice_html = ""
    if notice:
        safe_notice = html.escape(notice)
        notice_html = (
            f'<div style="margin-top:8px;font-size:13px;color:#475569;">{safe_notice}</div>'
        )
    return (
        f'<div style="padding:14px 18px;border-radius:10px;background:{bg};color:{fg};'
        f'border:1px solid {fg}33;font-family:system-ui,-apple-system,sans-serif;">'
        f'<div style="font-size:13px;font-weight:700;letter-spacing:0.06em;">{label}</div>'
        '<div style="font-size:26px;font-weight:800;margin-top:2px;">'
        f"Overall Peak Risk: {pct}</div>"
        f"{notice_html}"
        f"</div>"
    )


def _render_error_banner(message: str) -> str:
    safe_msg = html.escape(message)
    return (
        '<div style="padding:14px 18px;border-radius:10px;background:#fef2f2;color:#991b1b;'
        'border:1px solid #fecaca;font-family:system-ui,-apple-system,sans-serif;">'
        f"<strong>Input Needed:</strong> {safe_msg}</div>"
    )


def _format_reasons_table(reasons: list[dict[str, Any]]) -> list[list[str]]:
    if not reasons:
        return [["—", "—", "neutral", "0.000", "No strong risk-shifting features triggered."]]
    rows: list[list[str]] = []
    for reason in reasons:
        contrib = float(reason.get("contribution", 0.0))
        direction = (
            "▲ Increases risk"
            if reason.get("direction") == "increases_risk"
            else "▼ Decreases risk"
        )
        rows.append(
            [
                str(reason.get("label", reason.get("feature", ""))),
                str(reason.get("head", "")).upper(),
                direction,
                f"{contrib:+.3f}",
                str(reason.get("detail", "")),
            ]
        )
    return rows


def _example_values(index: int) -> tuple[Any, ...]:
    ex = EXAMPLES[index]
    return (
        ex["url"],
        ex["title"],
        ex["company"],
        ex["location"],
        ex["description"],
        ex["days_open"],
        ex["reposted"],
        ex["has_compensation"],
        ex["has_company_logo"],
    )


def analyze_posting(
    url: str | None,
    title: str | None,
    company: str | None,
    location: str | None,
    description: str | None,
    days_open: float | None,
    reposted: bool = False,
    has_compensation: bool = False,
    has_company_logo: bool = False,
    *,
    scorer: GhostJobScorer | None = None,
    fetch_fn: Callable[[str], FetchedPosting] | None = None,
) -> tuple[str, str, str, list[list[str]], str, str]:
    """Pure scoring handler shared by Gradio callbacks and unit tests."""
    clean_url = (url or "").strip()
    clean_title = (title or "").strip()
    clean_company = (company or "").strip()
    clean_location = (location or "").strip()
    clean_desc = (description or "").strip()

    if not clean_url and not clean_title and not clean_desc:
        return (
            _render_error_banner(
                "Please paste a Greenhouse/Lever/Ashby job URL or enter a job title / description."
            ),
            "**Ghost Risk:** —",
            "**Scam Risk:** —",
            [],
            "**ATS Liveness:** Not checked",
            "**Inference:** Skipped",
        )

    active_scorer = scorer if scorer is not None else GhostJobScorer()
    ats_verification: dict[str, Any] | None = None
    ats_status_md = "**ATS Liveness:** Not checked (no ATS URL provided)"
    merged_days_open: float | None = (
        float(days_open) if isinstance(days_open, (int, float)) and days_open >= 0 else None
    )
    merged_has_comp = bool(has_compensation)
    comp_text: str | None = None

    if clean_url:
        target = parse_ats_url(clean_url)
        if target is None:
            ats_status_md = (
                "**ATS Liveness:** Skipped (URL is not a public Greenhouse, Lever, or Ashby board)"
            )
        else:
            fetcher = fetch_fn if fetch_fn is not None else fetch_ats_posting
            fetched = fetcher(clean_url)
            ats_verification = fetched.ats_verification
            badge = {
                "active": "✅ ACTIVE",
                "missing": "🚨 MISSING / REMOVED",
                "error": "⚠️ CHECK FAILED",
                "skipped": "⏭️ SKIPPED",
            }.get(fetched.status, fetched.status.upper())
            ats_status_md = (
                f"**ATS Liveness ({fetched.platform or 'ats'}):** {badge} — {fetched.message}"
            )
            if fetched.job:
                clean_title = clean_title or str(fetched.job.get("title") or "")
                clean_company = clean_company or str(fetched.job.get("company") or "")
                clean_location = clean_location or str(fetched.job.get("location") or "")
                clean_desc = clean_desc or str(fetched.job.get("description") or "")
                if fetched.job.get("days_open") is not None:
                    merged_days_open = float(fetched.job["days_open"])
                if fetched.job.get("has_compensation") is True:
                    merged_has_comp = True
                if fetched.job.get("compensation_text"):
                    comp_text = str(fetched.job["compensation_text"])

    if not clean_title and not clean_desc:
        return (
            _render_error_banner(
                "Could not retrieve posting text from the URL. Please paste the job description "
                "manually below to analyze it."
            ),
            "**Ghost Risk:** —",
            "**Scam Risk:** —",
            [],
            ats_status_md,
            "**Inference:** Skipped (missing text after ATS fetch)",
        )

    job_payload: dict[str, Any] = {
        "title": clean_title,
        "company": clean_company,
        "location": clean_location,
        "description": clean_desc,
        "daysOpen": merged_days_open,
        "reposted": bool(reposted),
        "hasCompensation": merged_has_comp,
        "hasCompanyLogo": bool(has_company_logo),
    }
    if comp_text:
        job_payload["compensationText"] = comp_text

    result = active_scorer.score(job_payload, ats=ats_verification)
    badge_html = _render_badge(
        result["overallTier"],
        result["overallScore"],
        notice=result.get("notice"),
    )
    ghost_pct_md = (
        f"### Ghost Risk: {result['ghostScore'] * 100:.1f}% (`{result['ghostTier'].upper()}`)"
    )
    scam_pct_md = (
        f"### Scam Risk: {result['scamScore'] * 100:.1f}% (`{result['scamTier'].upper()}`)"
    )
    reasons_rows = _format_reasons_table(result["reasons"])
    telemetry_md = (
        f"**Latency:** `{result['latencyMs']:.2f} ms` | "
        f"**Backend:** `{result['backend']}` | "
        f"**Mode:** `{result['modelMode']}` | "
        f"**Cold Load:** `{result['coldLoadMs']:.1f} ms` | "
        f"**Placeholder Weights:** `{result['isPlaceholder']}`"
    )
    return badge_html, ghost_pct_md, scam_pct_md, reasons_rows, ats_status_md, telemetry_md


_HOW_IT_WORKS_MD = """
## Architecture & Calibration

```text
Job URL / Text
  ├──► Public ATS JSON API (Greenhouse / Lever / Ashby, 6s timeout)
  │       └─► active / missing status, posted_at (days_open), compensation flag
  └──► Head+Tail Truncation (256 + 256 tokens, preserving CLS/SEP)
          └─► Distilled INT8 ONNX Student Encoder (<= 35 MB, CPU / WebGPU / WASM)
                  └─► text_scam_logit, text_ghost_logit
                          │
                          ▼
              Late-Fusion Meta-Model (meta_model.json)
              • Temperature-scaled text logits (T_scam, T_ghost)
              • 10 structured metadata & linguistic features
              • Selective z-score standardization
              • Post-hoc Platt scaling (fit strictly on held-out cal split)
                          │
                          ▼
       Calibrated P(ghost), P(scam), Risk Tiers & Top-3 Reason Attributions
```

### Key Design Guarantees
- **Exact Extension Parity:** `space/scorer.py` mirrors `extension/src/meta_scorer.ts`,
  `features.ts`, and `utils.ts` (regexes, rounding, truncation, tie-breaking, Platt scaling).
- **Graceful Degradation:** When `student_int8.onnx` / `tokenizer.json` are not staged yet,
  scoring runs cleanly in metadata-only fallback mode with a visible notice banner.
- **No Fabricated Benchmarks:** Tab 2 reads live JSON reports from `eval/reports/*.json`
  and marks unfinished phases as pending.

## Chrome MV3 Extension (Local On-Device Inference)
The companion Chrome Manifest V3 extension runs the **exact same INT8 ONNX model and
`meta_model.json`** inside a `chrome.offscreen` document with **WebGPU → WASM** fallback and
locally bundled runtime assets (zero CDN requests, zero background-script ONNX imports).

## Privacy
- Submitted job text is processed transiently in memory and is **never logged, stored, or
  sent to third-party LLM APIs**.
- Optional live ATS checks only query public Greenhouse, Lever, or Ashby JSON endpoints
  when you provide a matching job URL.
"""


def build_app(scorer: GhostJobScorer | None = None) -> Any:
    """Build and return the 3-tab Gradio Blocks demo."""
    import gradio as gr

    active_scorer = scorer if scorer is not None else GhostJobScorer()
    status_detail = (
        f" — ⚠️ {active_scorer.notice}" if active_scorer.notice else " — ✅ Full ONNX model active."
    )
    startup_banner = (
        f"**Runtime Status:** Backend `{active_scorer.backend}` · "
        f"Mode `{active_scorer.model_mode}`{status_detail}"
    )

    def _run_analyze(
        url: str,
        title: str,
        company: str,
        location: str,
        description: str,
        days_open: float | None,
        reposted: bool,
        has_compensation: bool,
        has_company_logo: bool,
    ) -> tuple[str, str, str, list[list[str]], str, str]:
        return analyze_posting(
            url,
            title,
            company,
            location,
            description,
            days_open,
            reposted,
            has_compensation,
            has_company_logo,
            scorer=active_scorer,
        )

    def _refresh_benchmarks() -> str:
        return load_benchmark_summary()["markdown"]

    with gr.Blocks(title="Ghost-Job & Scam Posting Detector") as demo:
        gr.Markdown(
            "# 👻 Ghost-Job & Scam Posting Detector\n"
            "Calibrated ONNX + late-fusion detector for **ghost jobs** (stale/evergreen reqs) "
            "and **employment scams**.\n\n"
            f"{startup_banner}"
        )

        with gr.Tabs():
            with gr.Tab("Analyze Job Posting"):
                with gr.Row():
                    with gr.Column(scale=3):
                        url_in = gr.Textbox(
                            label="Job Posting URL (optional — GH / Lever / Ashby live check)",
                            placeholder="https://boards.greenhouse.io/company/jobs/1234567",
                        )
                        title_in = gr.Textbox(
                            label="Job Title",
                            placeholder="Senior Software Engineer",
                        )
                        with gr.Row():
                            company_in = gr.Textbox(label="Company", placeholder="Acme Corp")
                            location_in = gr.Textbox(
                                label="Location",
                                placeholder="San Francisco, CA / Remote",
                            )
                        desc_in = gr.Textbox(
                            label="Job Description",
                            lines=9,
                            placeholder="Paste the full job description text here...",
                        )
                        with gr.Row():
                            days_open_in = gr.Number(
                                label="Posting Age (days open, optional)",
                                value=None,
                                minimum=0,
                            )
                            reposted_in = gr.Checkbox(label="Reposted listing", value=False)
                            comp_in = gr.Checkbox(label="Salary disclosed", value=False)
                            logo_in = gr.Checkbox(label="Company logo present", value=True)
                        with gr.Row():
                            analyze_btn = gr.Button("Analyze Posting", variant="primary")
                            ex0_btn = gr.Button("Example: Fresh Legit Role")
                            ex1_btn = gr.Button("Example: Ghost Req")
                            ex2_btn = gr.Button("Example: Scam")

                    with gr.Column(scale=2):
                        badge_out = gr.HTML(label="Overall Risk Badge")
                        ghost_out = gr.Markdown("### Ghost Risk: —")
                        scam_out = gr.Markdown("### Scam Risk: —")
                        reasons_out = gr.Dataframe(
                            headers=["Signal", "Head", "Direction", "Contribution", "Detail"],
                            datatype=["str", "str", "str", "str", "str"],
                            label="Top-3 Contributing Reasons",
                            interactive=False,
                            wrap=True,
                        )
                        ats_out = gr.Markdown("**ATS Liveness:** Not checked")
                        telemetry_out = gr.Markdown("**Latency:** —")

                inputs = [
                    url_in,
                    title_in,
                    company_in,
                    location_in,
                    desc_in,
                    days_open_in,
                    reposted_in,
                    comp_in,
                    logo_in,
                ]
                outputs = [badge_out, ghost_out, scam_out, reasons_out, ats_out, telemetry_out]
                analyze_btn.click(_run_analyze, inputs=inputs, outputs=outputs)
                ex0_btn.click(lambda: _example_values(0), outputs=inputs)
                ex1_btn.click(lambda: _example_values(1), outputs=inputs)
                ex2_btn.click(lambda: _example_values(2), outputs=inputs)

            with gr.Tab("Model Benchmarks & Trade-offs"):
                bench_md = gr.Markdown(value=load_benchmark_summary()["markdown"])
                refresh_btn = gr.Button("Refresh Reports")
                refresh_btn.click(_refresh_benchmarks, outputs=[bench_md])

            with gr.Tab("How It Works & Privacy"):
                gr.Markdown(_HOW_IT_WORKS_MD)

    return demo


if __name__ == "__main__":
    build_app().launch()
