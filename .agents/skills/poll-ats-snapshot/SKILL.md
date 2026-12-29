---
name: poll-ats-snapshot
description: Poll the 128 verified public Greenhouse, Lever, and Ashby job boards into a date-partitioned raw snapshot, rebuild lifecycle parquet metrics, and verify schemas and tests.
---

# Poll ATS Snapshot & Rebuild Lifecycle Parquet

Use this workflow when capturing a new daily/weekly ATS snapshot or regenerating `data/processed/ats_postings.parquet`. Always use public ATS JSON APIs only — never scrape LinkedIn or Indeed.

## Steps

1. **Poll all verified boards (128 boards in `pipeline/boards.json`):**
   ```bash
   uv run python -m pipeline.ats_poller \
     --boards pipeline/boards.json \
     --out-dir data/raw/ats_snapshots \
     --max-rps 5.0 \
     --max-concurrency 4 \
     --max-retries 4 \
     --timeout 30.0
   ```
   - Optional flags:
     - `--snapshot-date YYYY-MM-DD` to override the UTC-today partition directory.
     - `--force` to re-fetch boards already recorded with `status: "ok"` in `checkpoint.json`.
   - **Checkpoint resume:** Interrupted runs automatically resume from `data/raw/ats_snapshots/<YYYY-MM-DD>/checkpoint.json`, skipping boards whose status is `"ok"` and whose JSON file exists on disk. Corrupt checkpoints reset cleanly with a warning.
   - **Rate limits:** Per-host token bucket caps throughput at `<= 5.0 req/s` with retry/backoff on HTTP 429 and 5xx errors.

2. **Rebuild longitudinal lifecycle metrics:**
   ```bash
   uv run python -m pipeline.lifecycle \
     --snapshots-dir data/raw/ats_snapshots \
     --out data/processed/ats_postings.parquet \
     --boards pipeline/boards.json
   ```
   Verify the printed summary reports `description_len median`, `boilerplate_ratio mean`, `title_vagueness mean`, `repost_count > 0`, and `content_hash_changes > 0`.

3. **Run unit & schema verification:**
   ```bash
   uv run pytest tests/test_ats_poller.py tests/test_schema.py -q
   ```

4. **Check snapshot health invariant:**
   - Confirm `data/raw/ats_snapshots/<YYYY-MM-DD>/checkpoint.json` exists and log `ok` vs. `error` board counts by ATS (`greenhouse`, `lever`, `ashby`).
   - Confirm `data/processed/ats_postings.parquet` exists and is non-empty.
   - Never commit raw snapshots or parquet files under `data/`.
