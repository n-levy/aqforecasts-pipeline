# Evaluation pipeline — groundwork

Core routines for the European Air Quality Forecasts evaluation, written
against protocol draft v1 (`../planning/PROTOCOL_DRAFT_v1.md`). This is
milestone M10 of `../planning/WEBSITE_PLAN_2026-11-14.md`. It captures real data
from the Atmosphere Data Store and the EEA, and its workflows run on GitHub
Actions in **dry-run mode**: files go under `dryrun/` in the R2 bucket and
nothing is published. Current state: `../planning/HANDOVER_2026-11-14.md`.

- `eaqf/locking.py` — SHA-256 hashing and daily manifests for forecast locking.
- `eaqf/scoring.py` — daily station-mean losses, paired differentials and
  7-day blocks (`weekly_blocks`).
- `eaqf/confseq.py` — empirical-Bernstein and asymptotic confidence sequences,
  the mixture e-process and e-BH. The boundary formulas were checked against
  machine-read copies of the source papers on 14 Nov 2026; a human comparison
  with the typeset PDFs is still open (protocol draft v1, §12.4).
- `tests/` — unit tests, including a simulation check of coverage.
- `analysis/design_analysis.py` — replay of the founding paper's 2025 residuals
  through the candidate sequences; results in `analysis/output/` and
  `../planning/DESIGN_ANALYSIS_2026-11-14.md`.

- `eaqf/correctors.py` — 30d-RBC, checked against the paper's stored values
  (`analysis/validate_rbc.py`).
- `eaqf/capture_cams.py` — one day of CAMS station forecasts (benchmark and raw
  reference) from the Atmosphere Data Store, as a canonical table with a hash
  manifest.
- `eaqf/capture_eea.py` — EEA up-to-date observations for a time window, with
  fixed quality rules and the link to CAMS stations through
  `data/station_map.csv` (built by `analysis/build_station_map.py`; rules
  compared with the paper's observations by `analysis/validate_eea_rules.py`).
  Both captures have run against the live services (15 Nov 2026).
- `.github/workflows/smoke-capture.yml` — manual test of both captures. Needs
  the repository secrets `ADS_API_URL` and `ADS_API_KEY`. Publishes nothing.
- `.github/workflows/test-partial-lock.yml` — manual: writes a partial lock for a
  throw-away day to the prefix `test_tmp/<run id>/` of the bucket (set through
  `R2_TEST_PREFIX`, tests only), checks its manifest and deletes the prefix.
- `.github/workflows/inspect.yml` — "Inspect stored days": shows what is stored
  for given days, including benchmark coverage by cell (`eaqf/inspect_days.py`).

- `eaqf/store.py` — write-once storage in the R2 bucket. Needs the secrets
  `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY` and the repository
  variable `R2_BUCKET`.
- `eaqf/contender.py` — the daily 30d-RBC forecast from today's benchmark, the
  benchmark of the previous 32 issue days and observations.
- `eaqf/obs_freeze.py` — the daily observation freeze. One EEA download a day,
  all hours: on issue day D it freezes calendar day D-3 (UTC; an hourly value is
  labelled with the end of its hour) as `observations/YYYY/MM/DD/observations_<day>.csv.gz`
  plus `manifest_observations_<day>.json` (SHA-256 of the file as stored,
  `frozen_utc`, `age_hours` of the day's last hour, `backfilled`, `catch_up`),
  write-once, under `dryrun/` in dry-run mode. Idempotent: a frozen day is not
  downloaded again; missing older days are frozen in date order in the same
  download. A day is not frozen (the step fails visibly) if a file failed to
  download or fewer than 30 % of the mapped sampling points report. The first
  run needs `--bootstrap` (workflow `bootstrap-observations.yml`), which freezes
  the 33 days before D-3 with `"backfilled": true`. The same download yields the
  lock-time **tail** (`observations_tail_<D>.csv.gz`: the values labelled D-2 00:00,
  D-2 16:00 and D-1 00:00 as available, exactly the contender's inputs beyond D-3), which the lock stores and hashes; it is used only for the
  contender window, never for scoring. Reason: the contender window ends 48 h
  before each slot's valid time, so slot D needs hours up to D-1 00 UTC, newer
  than D-3 (`planning/RECOMMENDATION_DATA_COLLECTION_2026-11-20.md`).
- `eaqf/lock_day.py`, `.github/workflows/lock-day.yml` — the daily step: CAMS
  capture, contender (window = frozen days D-33..D-3 + tail), one manifest,
  storage under
  `locked/YYYY/MM/DD/` (or `dryrun/locked/...`). The workflow runs, in this order and
  whatever the lock step reports: freeze observations, lock, timestamp, score from
  frozen files. Scheduled as a backup to the
  Cloudflare trigger. A real lock after 14:00 UTC is refused; a dry-run lock
  proceeds and the manifest records `locked_utc`, `deadline_utc` and `late`.
  CAMS publishes in stages (days 0-1 first, days 2-3 about half an hour or more
  later). A day is locked only when the archive reaches lead 95 h; before 13:07
  UTC a shorter archive gives status "incomplete" (exit 0, nothing stored) and the
  next cron retries. From 13:07 UTC on, whatever exists is locked with
  `"partial": true` and `"missing_slots"` in the manifest and report; scoring
  leaves those slots unscored ("no locked forecast") and the board counts the
  day under `locks.partial`.
  A non-fatal step stamps the manifest with OpenTimestamps (only a manifest that
  the lock wrote: a run that exits "incomplete" or "not available" leaves none).
  Stored files of a lock: `cams_<day>.zip` (as delivered), `cams_<day>.csv.gz`
  (all 96 lead hours), `cams_slots_<day>.csv`, `contender_30d_rbc_<day>.csv`,
  `observations_tail_<day>.csv.gz`, `manifest_<day>.json`.
  **Manifest schema 2** (`"schema_version": 2`; earlier manifests have no version
  and list plain `cams_<day>.csv` and `observations_used_<day>.csv`): `files`
  (written with the lock, hashes of the files as stored, `.gz` included),
  `input_files` (the frozen daily observation files read, with key, SHA-256,
  freezing time and age), `contender_input` (days used or missing, the tail),
  `partial`, `missing_slots`.
  **Verifying a lock:** download the day's files and run
  `python -m eaqf.verify_lock <folder>`, or `sha256sum <file>` on each file AS
  STORED (do not unpack the `.gz` first) and compare with `manifest_<day>.json`.
  The frozen observation files are under `observations/`, listed with their
  hashes in `input_files`. Code that reads stored tables handles both `.csv` and
  `.csv.gz` (`store.get_csv`), because old days stay as they are.
- `eaqf/shadow_g.py` — **shadow series G, unpublished.** The paper's pooled
  recalibration (OLS of obs − CAMS-MOS on {1, RAW, CAMS-MOS} over all sampling
  points, 30-day window ending 48 h before each target, refitted per target time;
  the registered `pooled_rolling`, copied line by line). RAW (the CAMS regional
  ensemble mean within 40 km) of issue day D exists only after the lock deadline,
  so G is computed afterwards from the lock's own inputs and the archive bucket's
  RAW, by a non-fatal step of `score.yml`. Stored under `shadow/YYYY/MM/DD/`
  (`shadow_g_<day>.csv`, `manifest_shadow_g_<day>.json`), never scored, released
  or published. Rows without RAW get no value (`raw_available` false); a day whose
  RAW is still missing 48 h after it ends is written with status `raw_missing`.
  Compact RAW extracts are kept under `shadow_inputs/raw40/`. Needs the secrets
  `ARCHIVE_R2_ACCESS_KEY_ID`, `ARCHIVE_R2_SECRET_ACCESS_KEY` (read-only token for
  the archive bucket) and the variable `ARCHIVE_R2_BUCKET`. Checked against the
  paper's registered G for October 2026 (`analysis/validate_shadow_g.py`).
- **Contender PR30 (G) locked with the day** (`--raw-step`, repository variable `LOCK_RAW_STEP=true`; protocol v1):
  `eaqf/capture_raw.py` requests the issue day's gridded CAMS ensemble (NO2, O3, PM10, PM2.5; leads 16, 24, 40, 48)
  and computes RAW with the archive's own code (`eaqf/paper_spatial`, `eaqf/archive_grid.py` and
  `data/archive_stations_v1.csv` are byte-identical copies from aqforecasts-archive). The lock stores
  `raw40_<day>.csv.gz` and `contender_g_<day>.csv`; the manifest designates PR30 as the contender and records the
  grid file's SHA-256 and the history RAW files used (each day's own locked raw40 file, else the shadow extract, else
  the archive). Before 13:07 UTC a day without RAW for all four pollutants and leads is not locked (the next run
  retries); from 13:07 UTC it is locked as partial and the cells without RAW have no PR30 forecast. No grid request
  starts after 13:30 UTC. 30d-RBC is still locked as a secondary series and not scored. Scoring scores the contender
  the manifest designates. `analysis/reproduce_locks.py` re-derives stored locks from their stored inputs.
- `eaqf/backfill.py`, `.github/workflows/backfill.yml` — past CAMS forecasts
  into `backfill/`, used only as history for the contender.

- `eaqf/score.py`, `eaqf/score_run.py`, `.github/workflows/score.yml` — scoring
  of each target time (00 and 16 UTC) once its observation day is frozen (day X
  is frozen on X+3): paired table per sampling point and cell scores with the
  30-station floor, from the frozen file; no download. The scores manifest
  records the frozen file used (key, hash, freezing time). Locks whose manifest
  arrived after the deadline are not scored; a slot missing in a partial lock
  is not scored ("no locked forecast"); days frozen by the bootstrap are history
  only and are not scored. Runs as a step of `lock-day.yml` and
  from `score.yml` (crons unchanged); running it twice is harmless. Dry-run mode.
  Targets scored before 22 Nov 2026 used a snapshot of their own
  (`observations_<tag>.csv`, retrieved 48 h or more after the target).
- `eaqf/ots_upgrade.py` — completes pending OpenTimestamps proofs (non-fatal
  step after scoring).
- `trigger/` — Cloudflare Worker that starts the lock and score workflows at
  fixed times, because GitHub's own schedules proved unreliable (on 16 Nov five
  of six lock attempts were dropped). GitHub's schedules stay as a backup.

- `eaqf/board.py`, `eaqf/board_run.py` — the board, recomputed from all stored
  scores after each scoring run: descriptive RMSE and MAE per cell, weekly
  blocks, the aggregate e-process and confidence sequence, cell e-processes
  with e-BH, the lock record, and scored sampling points per country and
  target time (from `counts_<target>.csv`, written by scoring). Stored as
  `board/board.json` with dated copies.
- `eaqf/publish.py`, `.github/publish_records.sh` — the public record
  (protocol §5): after each lock-day and score run, the lock manifests and
  their OpenTimestamps proofs, the score tables, country counts, score
  manifests and `board.json` of the last 10 days are committed to the
  `records` branch of this repository (dry runs under `dryrun/`). Write-once:
  an existing file is never replaced (except `board.json`). Forecasts, the
  observation tail and the paired tables (EEA values) are not published there.
  Non-fatal: a failure never affects the lock.
- `eaqf/release.py` — forecast release (protocol §5): after each score run,
  every locked issue day whose last target time has passed (from 00 UTC on
  D+4) is copied unchanged to the public bucket `R2_PUBLIC_BUCKET`
  (`aqforecasts-public`), under `forecasts/YYYY/MM/DD/` (dry runs under
  `dryrun/forecasts/`): CAMS zip and table, slot table, 30d-RBC forecasts,
  manifest and proofs, plus `forecasts/index.json`. Observation files are
  never released. Write-once. To be served at `data.aqforecasts.com`.

Not here yet: stale-forecast rule for a missed contender day, release of
files, the period explorer, the site's live board (M11), the daily run outside
dry-run mode.

## Running

Needs Python 3.10+, numpy, pandas and pyarrow.

    python -m unittest discover -s tests
    python analysis/design_analysis.py <residual_dir> analysis/output

`<residual_dir>` is
`../aqf/02_train_and_evaluate/five_methods_v1/data/station_hour_residuals_20261010`.
The script only reads from it.

Code licence: MIT (see `../website/LICENSE`).
