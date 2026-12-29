"""Leakage-free company-grouped and chronological dataset splitting."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SplitReport:
    """Audit summary emitted by :func:`company_time_split_with_report`."""

    n_input: int
    n_train: int
    n_cal: int
    n_test: int
    n_companies_train: int
    n_companies_cal: int
    n_companies_test: int
    dropped_null_company: int
    dropped_null_time: int
    dropped_cross_boundary: int
    time_col_used: str | None
    used_fallback_time: bool
    is_chronological: bool
    cutoff_train_cal: str | None
    cutoff_cal_test: str | None


def _normalize_company_series(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.lower()


def _resolve_time_column(
    df: pd.DataFrame,
    time_col: str,
    fallback_time_col: str | None,
    allow_no_timestamp: bool,
) -> tuple[str | None, bool]:
    if time_col in df.columns:
        parsed = pd.to_datetime(df[time_col], utc=True, errors="coerce")
        if parsed.notna().any():
            return time_col, False

    if fallback_time_col and fallback_time_col in df.columns:
        parsed = pd.to_datetime(df[fallback_time_col], utc=True, errors="coerce")
        if parsed.notna().any():
            return fallback_time_col, True

    if allow_no_timestamp:
        warnings.warn(
            f"No usable timestamps found in {time_col!r} or {fallback_time_col!r}; "
            "falling back to deterministic company-grouped split without chronology.",
            UserWarning,
            stacklevel=3,
        )
        return None, False

    raise ValueError(
        f"No usable timestamps found in {time_col!r} (fallback={fallback_time_col!r}). "
        "Provide timestamps or explicitly set allow_no_timestamp=True."
    )


def assert_split_invariants(
    train_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    company_col: str = "company",
    time_col: str | None = "posted_at",
    *,
    strict_time: bool = True,
) -> None:
    """Assert non-empty splits, zero company overlap, and chronological ordering."""
    for name, part in (("train", train_df), ("cal", cal_df), ("test", test_df)):
        if part.empty:
            raise AssertionError(f"Split {name!r} is empty")
        if company_col not in part.columns:
            raise AssertionError(f"Split {name!r} is missing company column {company_col!r}")

    train_cos = set(_normalize_company_series(train_df[company_col]).dropna())
    cal_cos = set(_normalize_company_series(cal_df[company_col]).dropna())
    test_cos = set(_normalize_company_series(test_df[company_col]).dropna())

    for a_name, a_set, b_name, b_set in (
        ("train", train_cos, "cal", cal_cos),
        ("train", train_cos, "test", test_cos),
        ("cal", cal_cos, "test", test_cos),
    ):
        overlap = a_set & b_set
        if overlap:
            sample = sorted(overlap)[:5]
            raise AssertionError(
                f"Company leakage detected between {a_name} and {b_name}: "
                f"{len(overlap)} overlapping companies (e.g., {sample})"
            )

    if time_col is None or time_col not in train_df.columns:
        return

    train_ts = pd.to_datetime(train_df[time_col], utc=True, errors="coerce")
    cal_ts = pd.to_datetime(cal_df[time_col], utc=True, errors="coerce")
    test_ts = pd.to_datetime(test_df[time_col], utc=True, errors="coerce")
    if train_ts.isna().any() or cal_ts.isna().any() or test_ts.isna().any():
        raise AssertionError(f"Null timestamps found in {time_col!r}")

    if strict_time:
        if not (train_ts.max() < cal_ts.min()):
            raise AssertionError(
                f"Chronology violated: max(train)={train_ts.max()} >= min(cal)={cal_ts.min()}"
            )
        if not (cal_ts.max() < test_ts.min()):
            raise AssertionError(
                f"Chronology violated: max(cal)={cal_ts.max()} >= min(test)={test_ts.min()}"
            )
    else:
        if not (train_ts.max() <= cal_ts.min() <= cal_ts.max() <= test_ts.min()):
            raise AssertionError(
                "Chronology violated: "
                f"train_max={train_ts.max()}, cal=[{cal_ts.min()}, {cal_ts.max()}], "
                f"test_min={test_ts.min()}"
            )


def _group_only_split(
    df: pd.DataFrame,
    company_col: str,
    train_frac: float,
    cal_frac: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, SplitReport]:
    norm_co = _normalize_company_series(df[company_col])
    valid_mask = norm_co.notna() & (norm_co != "")
    dropped_null_company = int((~valid_mask).sum())
    work = df.loc[valid_mask].copy()
    work_co = norm_co.loc[valid_mask]

    counts = work_co.value_counts().sort_index()
    companies = counts.index.to_numpy(dtype=object)
    if len(companies) < 3:
        raise ValueError(f"Need at least 3 distinct companies to split; got {len(companies)}")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(companies))
    shuffled_cos = companies[perm]

    total_rows = int(counts.sum())
    target_train = total_rows * train_frac
    target_cal = total_rows * (train_frac + cal_frac)

    assigned: dict[str, int] = {}
    assigned_set: set[int] = set()
    cum = 0
    n_cos = len(shuffled_cos)
    for idx, co in enumerate(shuffled_cos):
        remaining = n_cos - idx
        missing = [b for b in (0, 1, 2) if b not in assigned_set]
        if remaining <= len(missing):
            bucket = missing[0]
        elif cum < target_train:
            bucket = 0
        elif cum < target_cal:
            bucket = 1
        else:
            bucket = 2
        assigned[str(co)] = bucket
        assigned_set.add(bucket)
        cum += int(counts[co])

    # Guarantee no split is empty.
    for bucket in (0, 1, 2):
        if bucket in assigned.values():
            continue
        for co in list(assigned):
            cur = assigned[co]
            if sum(1 for v in assigned.values() if v == cur) > 1:
                assigned[co] = bucket
                break

    buckets = work_co.map(assigned)
    train_df = work.loc[buckets == 0].copy()
    cal_df = work.loc[buckets == 1].copy()
    test_df = work.loc[buckets == 2].copy()

    assert_split_invariants(train_df, cal_df, test_df, company_col=company_col, time_col=None)
    report = SplitReport(
        n_input=len(df),
        n_train=len(train_df),
        n_cal=len(cal_df),
        n_test=len(test_df),
        n_companies_train=len(set(work_co.loc[buckets == 0])),
        n_companies_cal=len(set(work_co.loc[buckets == 1])),
        n_companies_test=len(set(work_co.loc[buckets == 2])),
        dropped_null_company=dropped_null_company,
        dropped_null_time=0,
        dropped_cross_boundary=0,
        time_col_used=None,
        used_fallback_time=False,
        is_chronological=False,
        cutoff_train_cal=None,
        cutoff_cal_test=None,
    )
    return train_df, cal_df, test_df, report


def company_time_split_with_report(
    df: pd.DataFrame,
    company_col: str = "company",
    time_col: str = "posted_at",
    train_frac: float = 0.70,
    cal_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
    fallback_time_col: str | None = "fetched_at",
    allow_no_timestamp: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, SplitReport]:
    """Split postings with ZERO company overlap and strict chronological separation.

    Rows from companies that span multiple time windows are assigned to the single
    window holding the majority of that company's rows, and cross-boundary rows are
    dropped so neither company leakage nor temporal leakage can occur.
    """
    for frac_name, frac in (
        ("train_frac", train_frac),
        ("cal_frac", cal_frac),
        ("test_frac", test_frac),
    ):
        if frac <= 0.0:
            raise ValueError(f"{frac_name} must be > 0; got {frac}")
    if not math.isclose(train_frac + cal_frac + test_frac, 1.0, abs_tol=1e-6):
        raise ValueError(f"Fractions must sum to 1.0; got {train_frac + cal_frac + test_frac:.6f}")
    if company_col not in df.columns:
        raise ValueError(f"Missing company column {company_col!r}")
    if time_col not in df.columns and not (fallback_time_col and fallback_time_col in df.columns):
        if not allow_no_timestamp:
            raise ValueError(f"Missing timestamp column {time_col!r}")

    resolved_time_col, used_fallback = _resolve_time_column(
        df,
        time_col=time_col,
        fallback_time_col=fallback_time_col,
        allow_no_timestamp=allow_no_timestamp,
    )
    if resolved_time_col is None:
        return _group_only_split(df, company_col, train_frac, cal_frac, seed)

    norm_co = _normalize_company_series(df[company_col])
    valid_co = norm_co.notna() & (norm_co != "")
    dropped_null_company = int((~valid_co).sum())

    parsed_ts = pd.to_datetime(df[resolved_time_col], utc=True, errors="coerce")
    valid_ts = parsed_ts.notna()
    dropped_null_time = int((valid_co & ~valid_ts).sum())

    keep_mask = valid_co & valid_ts
    work = df.loc[keep_mask].copy()
    work_co = norm_co.loc[keep_mask]
    work_ts = parsed_ts.loc[keep_mask]

    if work.empty:
        raise ValueError("No rows left after dropping null company/timestamp values")

    ts_ns = work_ts.dt.as_unit("ns").astype("int64").to_numpy()
    unique_ts_ns = np.sort(np.unique(ts_ns))
    if len(unique_ts_ns) < 3:
        raise ValueError(
            "Need at least 3 distinct timestamps for strict chronological split; "
            f"got {len(unique_ts_ns)}"
        )

    q1_ns = float(np.quantile(ts_ns, train_frac))
    q2_ns = float(np.quantile(ts_ns, train_frac + cal_frac))

    idx1 = int(np.searchsorted(unique_ts_ns, q1_ns, side="left"))
    idx1 = max(1, min(idx1, len(unique_ts_ns) - 2))
    idx2 = int(np.searchsorted(unique_ts_ns, q2_ns, side="left"))
    idx2 = max(idx1 + 1, min(idx2, len(unique_ts_ns) - 1))

    t1_ns = int(unique_ts_ns[idx1])
    t2_ns = int(unique_ts_ns[idx2])
    t1 = pd.Timestamp(t1_ns, tz="UTC")
    t2 = pd.Timestamp(t2_ns, tz="UTC")

    win = np.where(ts_ns < t1_ns, 0, np.where(ts_ns < t2_ns, 1, 2))
    co_win_counts = (
        pd.DataFrame({"company": work_co.to_numpy(), "window": win})
        .groupby(["company", "window"])
        .size()
        .unstack(fill_value=0)
    )
    for col in (0, 1, 2):
        if col not in co_win_counts.columns:
            co_win_counts[col] = 0
    co_win_counts = co_win_counts[[0, 1, 2]].sort_index()

    # Majority window per company; ties favor rarer later splits (test > cal > train).
    assigned: dict[str, int] = {}
    for company_name, row in co_win_counts.iterrows():
        counts_list = [int(row[0]), int(row[1]), int(row[2])]
        best_win = max((2, 1, 0), key=lambda w: (counts_list[w], w))
        assigned[str(company_name)] = best_win

    # Ensure every window has at least one assigned company with rows in that window.
    for target_win in (2, 1, 0):
        has_company = any(
            assigned[co] == target_win and int(co_win_counts.loc[co, target_win]) > 0
            for co in assigned
        )
        if has_company:
            continue

        win_counts_by_assigned: dict[int, int] = {0: 0, 1: 0, 2: 0}
        for co, w in assigned.items():
            if int(co_win_counts.loc[co, w]) > 0:
                win_counts_by_assigned[w] += 1

        candidates = []
        for co, cur_w in assigned.items():
            rows_in_target = int(co_win_counts.loc[co, target_win])
            if rows_in_target <= 0:
                continue
            if win_counts_by_assigned[cur_w] <= 1:
                continue
            total_co_rows = int(co_win_counts.loc[co].sum())
            loss_ratio = 1.0 - (rows_in_target / total_co_rows)
            candidates.append((loss_ratio, -rows_in_target, str(co)))

        if not candidates:
            raise ValueError(
                "Cannot construct non-empty chronological zero-overlap split: "
                f"window {target_win} has no assignable company"
            )
        candidates.sort()
        assigned[candidates[0][2]] = target_win

    co_assigned = work_co.map(assigned).to_numpy()
    train_mask = (win == 0) & (co_assigned == 0)
    cal_mask = (win == 1) & (co_assigned == 1)
    test_mask = (win == 2) & (co_assigned == 2)

    train_df = work.loc[train_mask].copy()
    cal_df = work.loc[cal_mask].copy()
    test_df = work.loc[test_mask].copy()
    dropped_cross_boundary = int(len(work) - (len(train_df) + len(cal_df) + len(test_df)))

    assert_split_invariants(
        train_df,
        cal_df,
        test_df,
        company_col=company_col,
        time_col=resolved_time_col,
        strict_time=True,
    )

    report = SplitReport(
        n_input=len(df),
        n_train=len(train_df),
        n_cal=len(cal_df),
        n_test=len(test_df),
        n_companies_train=len(set(work_co.loc[train_mask])),
        n_companies_cal=len(set(work_co.loc[cal_mask])),
        n_companies_test=len(set(work_co.loc[test_mask])),
        dropped_null_company=dropped_null_company,
        dropped_null_time=dropped_null_time,
        dropped_cross_boundary=dropped_cross_boundary,
        time_col_used=resolved_time_col,
        used_fallback_time=used_fallback,
        is_chronological=True,
        cutoff_train_cal=t1.isoformat(),
        cutoff_cal_test=t2.isoformat(),
    )
    return train_df, cal_df, test_df, report


def company_time_split(
    df: pd.DataFrame,
    company_col: str = "company",
    time_col: str = "posted_at",
    train_frac: float = 0.70,
    cal_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
    fallback_time_col: str | None = "fetched_at",
    allow_no_timestamp: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convenience wrapper returning ``(train_df, cal_df, test_df)``."""
    train_df, cal_df, test_df, _ = company_time_split_with_report(
        df=df,
        company_col=company_col,
        time_col=time_col,
        train_frac=train_frac,
        cal_frac=cal_frac,
        test_frac=test_frac,
        seed=seed,
        fallback_time_col=fallback_time_col,
        allow_no_timestamp=allow_no_timestamp,
    )
    return train_df, cal_df, test_df
