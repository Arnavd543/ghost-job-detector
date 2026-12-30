"""Unit tests for ATS HTTP poller, rate limiter, schema-drift parsers, and lifecycle tracker."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path

import httpx
import pandas as pd
import pytest
import respx

from pipeline.ats_poller import (
    HostRateLimiter,
    build_board_url,
    fetch_board_with_retry,
    parse_ashby_payload,
    parse_greenhouse_payload,
    parse_lever_payload,
    parse_retry_after,
    poll_boards,
)
from pipeline.lifecycle import compute_lifecycle_frame

pytestmark = pytest.mark.unit

FETCHED_AT = datetime(2026, 2, 1, 12, 0, 0, tzinfo=UTC)


def test_parse_retry_after_variants() -> None:
    assert parse_retry_after("5") == pytest.approx(5.0)
    assert parse_retry_after("2.5") == pytest.approx(2.5)
    assert parse_retry_after("-3") == 0.0
    assert parse_retry_after(None) is None
    assert parse_retry_after("") is None
    assert parse_retry_after("not-a-date") is None

    future_dt = datetime.now(UTC) + timedelta(seconds=10)
    parsed = parse_retry_after(format_datetime(future_dt, usegmt=True))
    assert parsed is not None
    assert 0.0 <= parsed <= 12.0


async def test_host_rate_limiter_enforces_spacing() -> None:
    limiter = HostRateLimiter(max_rps=20.0, max_concurrency=2)  # min interval 0.05s
    timestamps: list[float] = []

    async def _hit() -> None:
        async with limiter.limit("boards-api.greenhouse.io"):
            timestamps.append(time.monotonic())

    await asyncio.gather(_hit(), _hit(), _hit())
    timestamps.sort()
    total_span = timestamps[-1] - timestamps[0]
    # 3 requests at max 20 rps require at least ~2 intervals (~0.10s, allow small timer jitter).
    assert total_span >= 0.085


@respx.mock
async def test_fetch_board_with_retry_429_respects_retry_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    delays: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)

    monkeypatch.setattr("pipeline.ats_poller.asyncio.sleep", fake_sleep)
    board = {"ats": "greenhouse", "token": "acme", "company": "Acme"}
    url = build_board_url("greenhouse", "acme")
    route = respx.get(url).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "3"}),
            httpx.Response(200, json={"jobs": [{"id": 1, "title": "Engineer"}]}),
        ]
    )

    limiter = HostRateLimiter(max_rps=100.0, max_concurrency=4)

    async def no_wait(_host: str) -> None:
        return None

    monkeypatch.setattr(limiter, "wait", no_wait)
    async with httpx.AsyncClient() as client:
        payload, status, _ = await fetch_board_with_retry(
            client, board, limiter, max_retries=3, base_backoff=0.1
        )

    assert status == 200
    assert payload["jobs"][0]["id"] == 1
    assert route.call_count == 2
    assert delays == [pytest.approx(3.0)]


@respx.mock
async def test_fetch_board_with_retry_429_exceeds_max_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    delays: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)

    monkeypatch.setattr("pipeline.ats_poller.asyncio.sleep", fake_sleep)
    board = {"ats": "lever", "token": "acme", "company": "Acme"}
    url = build_board_url("lever", "acme")
    route = respx.get(url).mock(return_value=httpx.Response(429, headers={"Retry-After": "1"}))

    limiter = HostRateLimiter(max_rps=100.0, max_concurrency=4)

    async def no_wait(_host: str) -> None:
        return None

    monkeypatch.setattr(limiter, "wait", no_wait)
    async with httpx.AsyncClient() as client:
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            await fetch_board_with_retry(client, board, limiter, max_retries=2, base_backoff=0.1)

    assert exc_info.value.response.status_code == 429
    assert route.call_count == 3  # initial attempt + 2 retries
    assert delays == [pytest.approx(1.0), pytest.approx(1.0)]


@respx.mock
async def test_fetch_board_with_retry_503_recovers(monkeypatch: pytest.MonkeyPatch) -> None:
    delays: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)

    monkeypatch.setattr("pipeline.ats_poller.asyncio.sleep", fake_sleep)
    board = {"ats": "ashby", "token": "acme", "company": "Acme"}
    url = build_board_url("ashby", "acme")
    route = respx.get(url).mock(
        side_effect=[
            httpx.Response(503),
            httpx.Response(200, json={"jobs": []}),
        ]
    )

    limiter = HostRateLimiter(max_rps=100.0, max_concurrency=4)

    async def no_wait(_host: str) -> None:
        return None

    monkeypatch.setattr(limiter, "wait", no_wait)
    async with httpx.AsyncClient() as client:
        payload, status, _ = await fetch_board_with_retry(
            client, board, limiter, max_retries=2, base_backoff=0.5
        )

    assert status == 200
    assert payload == {"jobs": []}
    assert route.call_count == 2
    assert len(delays) == 1
    assert delays[0] >= 0.5


@respx.mock
async def test_fetch_board_with_retry_404_does_not_retry() -> None:
    board = {"ats": "greenhouse", "token": "missing", "company": "Missing"}
    url = build_board_url("greenhouse", "missing")
    route = respx.get(url).mock(return_value=httpx.Response(404))

    limiter = HostRateLimiter(max_rps=100.0, max_concurrency=4)
    async with httpx.AsyncClient() as client:
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            await fetch_board_with_retry(client, board, limiter, max_retries=4)

    assert exc_info.value.response.status_code == 404
    assert route.call_count == 1


@respx.mock
async def test_poll_boards_checkpoint_resume_skips_completed(tmp_path: Path) -> None:
    boards = [
        {"ats": "greenhouse", "token": "alpha", "company": "Alpha"},
        {"ats": "lever", "token": "beta", "company": "Beta"},
    ]
    gh_route = respx.get(build_board_url("greenhouse", "alpha")).mock(
        return_value=httpx.Response(200, json={"jobs": [{"id": 1, "title": "Eng"}]})
    )
    lv_route = respx.get(build_board_url("lever", "beta")).mock(
        return_value=httpx.Response(200, json=[{"id": "b1", "text": "Designer"}])
    )

    ckpt1 = await poll_boards(
        boards, tmp_path, snapshot_date="2026-02-01", max_rps=100.0, max_concurrency=4
    )
    assert gh_route.call_count == 1
    assert lv_route.call_count == 1
    assert ckpt1["boards"]["greenhouse:alpha"]["status"] == "ok"
    assert ckpt1["boards"]["lever:beta"]["status"] == "ok"
    assert (tmp_path / "2026-02-01" / "greenhouse" / "alpha.json").exists()
    assert (tmp_path / "2026-02-01" / "lever" / "beta.json").exists()
    assert (tmp_path / "2026-02-01" / "checkpoint.json").exists()

    # Second run with identical snapshot_date must perform 0 HTTP requests.
    ckpt2 = await poll_boards(
        boards, tmp_path, snapshot_date="2026-02-01", max_rps=100.0, max_concurrency=4
    )
    assert gh_route.call_count == 1
    assert lv_route.call_count == 1
    assert ckpt2["boards"]["greenhouse:alpha"]["status"] == "ok"
    assert ckpt2["boards"]["lever:beta"]["status"] == "ok"


def test_parse_greenhouse_schema_drift_and_double_escaped_html() -> None:
    assert parse_greenhouse_payload([], "acme", "Acme", FETCHED_AT) == []
    assert parse_greenhouse_payload({"jobs": "not-a-list"}, "acme", "Acme", FETCHED_AT) == []
    assert parse_greenhouse_payload({"jobs": []}, "acme", "Acme", FETCHED_AT) == []

    payload = {
        "jobs": [
            "not-a-dict",
            {"id": None, "title": "Broken"},
            {"id": 101, "title": None},
            {
                "id": 202,
                "title": "Staff Backend Engineer",
                "content": "&lt;div&gt;&lt;p&gt;Build&nbsp;APIs&lt;/p&gt;&lt;/div&gt;",
                "location": {"name": "Remote - US"},
                "first_published": "not-a-timestamp",
                "updated_at": None,
                "pay_input_ranges": [
                    {"min_cents": 18000000, "max_cents": 22000000, "currency_type": "USD"}
                ],
            },
        ]
    }
    postings = parse_greenhouse_payload(payload, "acme", "Acme", FETCHED_AT)
    assert len(postings) == 1
    p = postings[0]
    assert p.id == "greenhouse:acme:202"
    assert p.description_text == "Build APIs"
    assert p.remote is True
    assert p.posted_at is None
    assert p.has_compensation is True
    assert p.salary_min == pytest.approx(180000.0)
    assert p.salary_max == pytest.approx(220000.0)


def test_parse_lever_schema_drift_epoch_ms_and_salary_range() -> None:
    assert parse_lever_payload({"jobs": []}, "acme", "Acme", FETCHED_AT) == []
    assert parse_lever_payload([], "acme", "Acme", FETCHED_AT) == []

    created_ms = 1_700_000_000_000
    payload = [
        42,
        {"id": "bad"},  # missing title
        {
            "id": "lv-1",
            "text": "Data Engineer",
            "description": "<p>Build pipelines</p>",
            "createdAt": created_ms,
            "categories": {"location": "New York, NY"},
            "workplaceType": "remote",
            "salaryRange": {
                "min": 140000,
                "max": 175000,
                "currency": "USD",
                "interval": "per-year",
            },
        },
    ]
    postings = parse_lever_payload(payload, "acme", "Acme", FETCHED_AT)
    assert len(postings) == 1
    p = postings[0]
    assert p.id == "lever:acme:lv-1"
    assert p.description_text == "Build pipelines"
    assert p.posted_at == datetime.fromtimestamp(created_ms / 1000.0, tz=UTC)
    assert p.remote is True
    assert p.has_compensation is True
    assert p.salary_min == pytest.approx(140000.0)
    assert p.salary_max == pytest.approx(175000.0)


def test_parse_ashby_schema_drift_compensation_and_remote() -> None:
    assert parse_ashby_payload([], "acme", "Acme", FETCHED_AT) == []
    assert parse_ashby_payload({"jobs": None}, "acme", "Acme", FETCHED_AT) == []
    assert parse_ashby_payload({"jobs": []}, "acme", "Acme", FETCHED_AT) == []

    payload = {
        "jobs": [
            {"id": "bad-no-title"},
            {
                "id": "ash-1",
                "title": "ML Engineer",
                "descriptionHtml": "<p>Train models</p>",
                "isRemote": True,
                "publishedAt": "2026-01-01T00:00:00Z",
                "compensation": {
                    "compensationTierSummary": "$160K - $210K",
                    "summaryComponents": [
                        {
                            "compensationType": "Equity",
                            "minValue": 10000,
                            "maxValue": 20000,
                        },
                        {
                            "compensationType": "Salary",
                            "minValue": 160000,
                            "maxValue": 210000,
                            "currencyCode": "USD",
                            "interval": "1 YEAR",
                        },
                    ],
                },
            },
            {
                "id": "ash-2",
                "title": "Platform Engineer",
                "descriptionPlain": "Run k8s",
                "isRemote": False,
                "compensation": {
                    "compensationTiers": [
                        {
                            "components": [
                                {
                                    "compensationType": "Salary",
                                    "minValue": 150000,
                                    "maxValue": 190000,
                                    "currencyCode": "USD",
                                }
                            ]
                        }
                    ]
                },
            },
        ]
    }
    postings = parse_ashby_payload(payload, "acme", "Acme", FETCHED_AT)
    assert len(postings) == 2
    p1, p2 = postings
    assert p1.remote is True
    assert p1.has_compensation is True
    assert p1.salary_min == pytest.approx(160000.0)
    assert p1.salary_max == pytest.approx(210000.0)
    assert p2.remote is False
    assert p2.has_compensation is True
    assert p2.salary_min == pytest.approx(150000.0)
    assert p2.salary_max == pytest.approx(190000.0)


def test_compute_lifecycle_frame_multi_snapshot(tmp_path: Path) -> None:
    def _write_snap(date_str: str, jobs: list[dict[str, object]]) -> None:
        gh_dir = tmp_path / date_str / "greenhouse"
        gh_dir.mkdir(parents=True, exist_ok=True)
        (gh_dir / "acme.json").write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
        ckpt = {
            "snapshot_date": date_str,
            "boards": {
                "greenhouse:acme": {
                    "company": "Acme Corp",
                    "fetched_at": f"{date_str}T00:00:00+00:00",
                    "status": "ok",
                }
            },
        }
        (tmp_path / date_str / "checkpoint.json").write_text(json.dumps(ckpt), encoding="utf-8")

    # Day 0: job 1 (disappears on day 10, reappears on day 20), job 2 (changes description),
    # job 4 (closes after day 0, replaced by job 5 with same title on day 10).
    _write_snap(
        "2026-01-01",
        [
            {"id": 1, "title": "Backend Engineer", "content": "<p>Original A</p>"},
            {"id": 2, "title": "Frontend Engineer", "content": "<p>V1</p>"},
            {"id": 4, "title": "Staff SRE", "content": "<p>Original SRE</p>"},
        ],
    )
    # Day 10: job 1 absent (still opens again day 20 -> concurrent), job 2 edited,
    # job 3 new ID with same title as job 1, job 5 new ID replacing closed job 4.
    _write_snap(
        "2026-01-11",
        [
            {"id": 2, "title": "Frontend Engineer", "content": "<p>V2</p>"},
            {"id": 3, "title": "  backend   engineer ", "content": "<p>Parallel headcount</p>"},
            {"id": 5, "title": "  staff   sre ", "content": "<p>Reposted SRE</p>"},
        ],
    )
    # Day 20: job 1 reappears, job 2 unchanged from V2, job 3 & 5 still present.
    _write_snap(
        "2026-01-21",
        [
            {"id": 1, "title": "Backend Engineer", "content": "<p>Original A</p>"},
            {"id": 2, "title": "Frontend Engineer", "content": "<p>V2</p>"},
            {"id": 3, "title": "backend engineer", "content": "<p>Parallel headcount</p>"},
            {"id": 5, "title": "staff sre", "content": "<p>Reposted SRE</p>"},
        ],
    )

    df, board_counts = compute_lifecycle_frame(tmp_path, boards_path=None)
    assert board_counts == {"greenhouse": 1}
    by_id = df.set_index("id")

    j1 = by_id.loc["greenhouse:acme:1"]
    assert j1["first_seen"] == pd.Timestamp("2026-01-01T00:00:00Z")
    assert j1["last_seen"] == pd.Timestamp("2026-01-21T00:00:00Z")
    assert j1["days_open"] == pytest.approx(20.0)
    assert j1["n_snapshots_seen"] == 2
    assert j1["repost_count"] == 1  # disappeared day 11, reappeared day 21
    assert j1["content_hash_changes"] == 0

    j2 = by_id.loc["greenhouse:acme:2"]
    assert j2["days_open"] == pytest.approx(20.0)
    assert j2["n_snapshots_seen"] == 3
    assert j2["content_hash_changes"] == 1
    assert j2["repost_count"] == 0

    j3 = by_id.loc["greenhouse:acme:3"]
    assert j3["first_seen"] == pd.Timestamp("2026-01-11T00:00:00Z")
    assert j3["last_seen"] == pd.Timestamp("2026-01-21T00:00:00Z")
    assert j3["days_open"] == pytest.approx(10.0)
    assert j3["n_snapshots_seen"] == 2
    assert j3["repost_count"] == 0  # job 1 still open at day 21 -> parallel headcount, not repost

    j5 = by_id.loc["greenhouse:acme:5"]
    assert j5["repost_count"] == 1  # job 4 closed on day 0 strictly before job 5 opened on day 11


@respx.mock
async def test_poll_boards_sanitizes_special_token_and_roundtrips(tmp_path: Path) -> None:
    token = "acme/sub?team=1"
    boards = [{"ats": "greenhouse", "token": token, "company": "Acme Sub"}]
    respx.get(build_board_url("greenhouse", token)).mock(
        return_value=httpx.Response(200, json={"jobs": [{"id": 99, "title": "Eng"}]})
    )
    ckpt = await poll_boards(
        boards, tmp_path, snapshot_date="2026-02-02", max_rps=100.0, max_concurrency=1
    )
    rec = ckpt["boards"][f"greenhouse:{token}"]
    assert rec["status"] == "ok"
    assert rec["path"] == "greenhouse/acme%2Fsub%3Fteam%3D1.json"
    assert (tmp_path / "2026-02-02" / rec["path"]).is_file()

    # Round-trip unquote in compute_lifecycle_frame recovers original board key & company.
    df, _ = compute_lifecycle_frame(tmp_path, boards_path=None)
    row = df.iloc[0]
    assert row["board_token"] == token
    assert row["company"] == "Acme Sub"
