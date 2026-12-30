"""Longitudinal lifecycle tracker for snapshotted public ATS job postings."""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import numpy as np
import pandas as pd

from pipeline.ats_poller import SUPPORTED_ATS, parse_board_payload
from pipeline.schema import JobPosting, _parse_utc_datetime
from pipeline.text_utils import (
    compute_title_vagueness,
    extract_boilerplate_ratio,
    normalize_whitespace,
)

logger = logging.getLogger(__name__)

_DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _normalize_key(text: str) -> str:
    return normalize_whitespace(text).lower()


@dataclass
class _PostingHistory:
    latest: JobPosting
    first_seen: datetime
    last_seen: datetime
    earliest_posted_at: datetime | None
    latest_updated_at: datetime | None
    snapshot_indices: list[int] = field(default_factory=list)
    hashes: list[str] = field(default_factory=list)
    last_snapshot_idx: int = -1

    def record(self, posting: JobPosting, snapshot_idx: int) -> None:
        if posting.fetched_at < self.first_seen:
            self.first_seen = posting.fetched_at
        if posting.fetched_at >= self.last_seen:
            self.last_seen = posting.fetched_at
            self.latest = posting

        if posting.posted_at is not None and (
            self.earliest_posted_at is None or posting.posted_at < self.earliest_posted_at
        ):
            self.earliest_posted_at = posting.posted_at

        if posting.updated_at is not None and (
            self.latest_updated_at is None or posting.updated_at > self.latest_updated_at
        ):
            self.latest_updated_at = posting.updated_at

        if snapshot_idx != self.last_snapshot_idx:
            self.snapshot_indices.append(snapshot_idx)
            self.hashes.append(posting.content_hash)
            self.last_snapshot_idx = snapshot_idx
        elif self.hashes and self.hashes[-1] != posting.content_hash:
            self.hashes[-1] = posting.content_hash


def _discover_snapshot_dirs(snapshots_dir: Path) -> list[Path]:
    if not snapshots_dir.exists():
        raise FileNotFoundError(f"Snapshots directory does not exist: {snapshots_dir}")

    date_dirs = sorted(
        p for p in snapshots_dir.iterdir() if p.is_dir() and _DATE_DIR_RE.match(p.name)
    )
    if date_dirs:
        return date_dirs

    # Allow pointing directly at a single snapshot directory containing ats subdirs.
    if any((snapshots_dir / ats).is_dir() for ats in SUPPORTED_ATS):
        return [snapshots_dir]

    return []


def _default_snapshot_dt(snap_dir: Path) -> datetime:
    if _DATE_DIR_RE.match(snap_dir.name):
        return datetime.strptime(snap_dir.name, "%Y-%m-%d").replace(tzinfo=UTC)
    return datetime.fromtimestamp(snap_dir.stat().st_mtime, tz=UTC)


def _load_checkpoint_meta(snap_dir: Path) -> dict[str, dict[str, Any]]:
    ckpt_path = snap_dir / "checkpoint.json"
    if not ckpt_path.exists():
        return {}
    try:
        data = json.loads(ckpt_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Could not read checkpoint %s: %s", ckpt_path, exc)
        return {}
    boards = data.get("boards")
    if not isinstance(boards, dict):
        return {}
    return {str(k): v for k, v in boards.items() if isinstance(v, dict)}


def _load_boards_lookup(boards_path: Path | None) -> dict[str, str]:
    if boards_path is None or not boards_path.exists():
        return {}
    try:
        raw = json.loads(boards_path.read_text(encoding="utf-8"))
        entries = raw.get("boards", []) if isinstance(raw, dict) else raw
        lookup: dict[str, str] = {}
        for item in entries:
            if isinstance(item, dict) and item.get("ats") and item.get("token"):
                key = f"{str(item['ats']).lower()}:{item['token']}"
                if item.get("company"):
                    lookup[key] = str(item["company"])
        return lookup
    except Exception as exc:
        logger.warning("Could not read boards lookup %s: %s", boards_path, exc)
        return {}


def compute_lifecycle_frame(
    snapshots_dir: Path,
    *,
    boards_path: Path | None = Path("pipeline/boards.json"),
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Parse chronological ATS snapshots and compute per-posting lifecycle metrics."""
    snap_dirs = _discover_snapshot_dirs(snapshots_dir)
    if not snap_dirs:
        raise ValueError(f"No snapshot directories found under {snapshots_dir}")

    boards_lookup = _load_boards_lookup(boards_path)
    histories: dict[str, _PostingHistory] = {}
    # Maps (company_norm, title_norm) -> set of posting IDs observed with that title
    title_seen_ids: dict[tuple[str, str], set[str]] = {}
    boards_by_ats: dict[str, set[str]] = {}

    for snap_idx, snap_dir in enumerate(snap_dirs):
        ckpt_meta = _load_checkpoint_meta(snap_dir)
        fallback_dt = _default_snapshot_dt(snap_dir)

        for ats in sorted(SUPPORTED_ATS):
            ats_dir = snap_dir / ats
            if not ats_dir.is_dir():
                continue

            for snap_file in sorted(ats_dir.glob("*.json")):
                token = unquote(snap_file.stem)
                board_key = f"{ats}:{token}"
                meta = ckpt_meta.get(board_key, {})
                company = str(meta.get("company") or boards_lookup.get(board_key) or token)

                raw_fetched = meta.get("fetched_at")
                try:
                    fetched_at = (
                        _parse_utc_datetime(raw_fetched, allow_none=False)
                        if raw_fetched
                        else fallback_dt
                    )
                except Exception:
                    fetched_at = fallback_dt
                assert fetched_at is not None

                try:
                    payload = json.loads(snap_file.read_text(encoding="utf-8"))
                except Exception as exc:
                    logger.warning("Skipping corrupt snapshot %s: %s", snap_file, exc)
                    continue

                boards_by_ats.setdefault(ats, set()).add(token)
                postings = parse_board_payload(ats, payload, token, company, fetched_at)

                for posting in postings:
                    hist = histories.get(posting.id)
                    if hist is None:
                        histories[posting.id] = _PostingHistory(
                            latest=posting,
                            first_seen=posting.fetched_at,
                            last_seen=posting.fetched_at,
                            earliest_posted_at=posting.posted_at,
                            latest_updated_at=posting.updated_at,
                            snapshot_indices=[snap_idx],
                            hashes=[posting.content_hash],
                            last_snapshot_idx=snap_idx,
                        )
                    else:
                        hist.record(posting, snap_idx)

                    ct_key = (_normalize_key(posting.company), _normalize_key(posting.title))
                    title_seen_ids.setdefault(ct_key, set()).add(posting.id)

    rows: list[dict[str, Any]] = []
    for posting_id, hist in histories.items():
        p = hist.latest
        posted_at = hist.earliest_posted_at
        if posted_at is not None and posted_at <= hist.last_seen:
            anchor = min(posted_at, hist.first_seen)
        else:
            anchor = hist.first_seen
        days_open = max(0.0, (hist.last_seen - anchor).total_seconds() / 86400.0)

        # Gaps where the same posting ID disappeared for >= 1 snapshot and returned.
        disappear_reappear = sum(
            1
            for prev_idx, curr_idx in zip(
                hist.snapshot_indices, hist.snapshot_indices[1:], strict=False
            )
            if curr_idx - prev_idx > 1
        )

        # Distinct IDs sharing (company, normalized_title) whose last snapshot closed
        # strictly before this posting first appeared (excludes parallel headcount).
        ct_key = (_normalize_key(p.company), _normalize_key(p.title))
        my_first_idx = hist.snapshot_indices[0]
        prior_same_title = sum(
            1
            for other_id in title_seen_ids.get(ct_key, set())
            if other_id != posting_id and histories[other_id].snapshot_indices[-1] < my_first_idx
        )
        repost_count = disappear_reappear + prior_same_title

        content_hash_changes = sum(
            1
            for prev_h, curr_h in zip(hist.hashes, hist.hashes[1:], strict=False)
            if curr_h != prev_h
        )

        desc = p.description_text
        boilerplate_ratio = p.metadata.get("boilerplate_ratio")
        if not isinstance(boilerplate_ratio, (int, float)):
            boilerplate_ratio = extract_boilerplate_ratio(desc)
        title_vagueness = p.metadata.get("title_vagueness")
        if not isinstance(title_vagueness, (int, float)):
            title_vagueness = compute_title_vagueness(p.title)

        rows.append(
            {
                "id": p.id,
                "source": p.source,
                "board_token": p.board_token,
                "company": p.company,
                "title": p.title,
                "description_text": desc,
                "location": p.location,
                "remote": p.remote,
                "has_compensation": bool(p.has_compensation),
                "salary_min": p.salary_min,
                "salary_max": p.salary_max,
                "posted_at": posted_at,
                "updated_at": hist.latest_updated_at,
                "first_seen": hist.first_seen,
                "last_seen": hist.last_seen,
                "days_open": float(days_open),
                "repost_count": int(repost_count),
                "content_hash_changes": int(content_hash_changes),
                "description_len": len(desc),
                "boilerplate_ratio": float(boilerplate_ratio),
                "title_vagueness": float(title_vagueness),
                "content_hash": p.content_hash,
                "url": p.url,
                "n_snapshots_seen": len(hist.snapshot_indices),
                "label_ghost": None,
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        for col in ("posted_at", "updated_at", "first_seen", "last_seen"):
            df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
        df["remote"] = df["remote"].astype("boolean")
        df["has_compensation"] = df["has_compensation"].astype("bool")
        for col in (
            "salary_min",
            "salary_max",
            "days_open",
            "boilerplate_ratio",
            "title_vagueness",
        ):
            df[col] = df[col].astype("float64")
        for col in ("repost_count", "content_hash_changes", "description_len", "n_snapshots_seen"):
            df[col] = df[col].astype("int64")
        df["label_ghost"] = pd.Series([pd.NA] * len(df), dtype="Int64")
        df = df.sort_values(["source", "company", "id"]).reset_index(drop=True)

    board_counts = {ats: len(tokens) for ats, tokens in sorted(boards_by_ats.items())}
    return df, board_counts


def print_summary(df: pd.DataFrame, board_counts: dict[str, int]) -> None:
    """Print descriptive summary statistics for the tracked ATS postings."""
    print("=== ATS Lifecycle Summary ===")
    print(f"Total unique postings: {len(df):,}")
    print(f"Total boards parsed:   {sum(board_counts.values())} {board_counts}")
    if df.empty:
        return

    print("\nPostings by ATS:")
    for source, count in df["source"].value_counts().sort_index().items():
        print(f"  {source:12s}: {count:,}")

    posted_null_rate = float(df["posted_at"].isna().mean())
    comp_rate = float(df["has_compensation"].mean())
    remote_true = int((df["remote"] == True).sum())  # noqa: E712
    print(f"\nposted_at null rate:   {posted_null_rate:.2%}")
    print(f"has_compensation rate: {comp_rate:.2%}")
    print(f"remote == True count:  {remote_true:,} ({remote_true / len(df):.2%})")

    days = df["days_open"].dropna().to_numpy(dtype=np.float64)
    if len(days):
        p10, p25, p50, p75, p90 = np.percentile(days, [10, 25, 50, 75, 90])
        print("\ndays_open distribution:")
        print(
            f"  p10={p10:.1f}  p25={p25:.1f}  p50={p50:.1f}  "
            f"p75={p75:.1f}  p90={p90:.1f}  max={days.max():.1f}"
        )
        print(f"  days_open >= 30: {(days >= 30).sum():,} ({(days >= 30).mean():.2%})")
        print(f"  days_open >= 60: {(days >= 60).sum():,} ({(days >= 60).mean():.2%})")
        print(f"  days_open >= 90: {(days >= 90).sum():,} ({(days >= 90).mean():.2%})")

    print(f"\ndescription_len median: {df['description_len'].median():.0f} chars")
    print(f"boilerplate_ratio mean: {df['boilerplate_ratio'].mean():.3f}")
    print(f"title_vagueness mean:   {df['title_vagueness'].mean():.3f}")
    print(f"repost_count > 0:       {int((df['repost_count'] > 0).sum()):,}")
    print(f"content_hash_changes>0: {int((df['content_hash_changes'] > 0).sum()):,}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute lifecycle metrics across ATS snapshot directories."
    )
    parser.add_argument(
        "--snapshots-dir",
        type=Path,
        default=Path("data/raw/ats_snapshots"),
        help="Directory containing YYYY-MM-DD ATS snapshot subdirectories.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/processed/ats_postings.parquet"),
        help="Output Parquet path.",
    )
    parser.add_argument(
        "--boards",
        type=Path,
        default=Path("pipeline/boards.json"),
        help="Optional boards manifest for company display-name fallback.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _build_parser().parse_args(argv)
    df, board_counts = compute_lifecycle_frame(args.snapshots_dir, boards_path=args.boards)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    logger.info("Wrote %d postings to %s", len(df), args.out)
    print_summary(df, board_counts)


if __name__ == "__main__":
    main()
