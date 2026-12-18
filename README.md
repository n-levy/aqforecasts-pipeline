# Records of European Air Quality Forecasts

Written by the evaluation pipeline; do not edit by hand.

- `locked/YYYY/MM/DD/manifest_<day>.json`: SHA-256 of every file locked for that issue day,
  committed before the 14:00 UTC deadline; `.ots` is its OpenTimestamps proof
  (`.complete.ots` once anchored in a Bitcoin block).
- `scores/YYYY/MM/DD/`: cell scores, scored sampling points by country, and a manifest per target time.
- `board/board.json`: the board, recomputed after each scoring run.
- `dryrun/`: the same layout for test runs before the record started; never part of the record.

Files are write-once; the git history shows when each was added.
