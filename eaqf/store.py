"""Working store: an S3-compatible bucket (Cloudflare R2).

Credentials come from the environment and are never written anywhere:
R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, and the bucket name in
R2_BUCKET.  Locked files are write-once: `put` refuses to replace an object
unless told otherwise.

Layout (keys):
  locked/YYYY/MM/DD/<file>        forecasts and manifest locked on issue day
  observations/YYYY/MM/DD/<file>  observation snapshots, by retrieval day
  scores/YYYY/MM/DD/<file>        scores and paired errors, by target day
  diagnostics/...                 one-off checks (e.g. revision_check); never scored
  backfill/YYYY/MM/DD/<file>      forecasts retrieved after their issue day, used
                                  only as history for the contender (never dry-run prefixed)
  dryrun/...                      the same layout during unpublished dry runs
"""
from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

KINDS = ("locked", "observations", "backfill", "scores", "shadow")
REQUIRED_ENV = ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET")


class AlreadyExists(Exception):
    pass


def day_prefix(kind: str, day: dt.date, dry_run: bool = False) -> str:
    if kind not in KINDS:
        raise ValueError(kind)
    # R2_TEST_PREFIX is for tests only: it puts every key under a throw-away prefix.
    test = os.environ.get("R2_TEST_PREFIX", "").strip("/")
    return f"{test + '/' if test else ''}{'dryrun/' if dry_run and kind != 'backfill' else ''}{kind}/{day:%Y/%m/%d}/"


def missing_env(env=os.environ) -> list[str]:
    return [k for k in REQUIRED_ENV if not env.get(k)]


def client(env=os.environ):
    import boto3

    miss = missing_env(env)
    if miss:
        raise RuntimeError("missing environment variables: " + ", ".join(miss))
    return boto3.client(
        "s3",
        endpoint_url=f"https://{env['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
        aws_access_key_id=env["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=env["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
    )


def exists(s3, bucket: str, key: str) -> bool:
    from botocore.exceptions import ClientError

    try:
        s3.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
            return False
        raise


def last_modified(s3, bucket: str, key: str):
    """The bucket's own time of the last write of an object (UTC), or None."""
    from botocore.exceptions import ClientError

    try:
        t = s3.head_object(Bucket=bucket, Key=key).get("LastModified")
    except ClientError:
        return None
    if t is None:
        return None
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def put(s3, bucket: str, key: str, path, overwrite: bool = False) -> str:
    if not overwrite and exists(s3, bucket, key):
        raise AlreadyExists(key)
    s3.upload_file(str(path), bucket, key)
    return key


def put_day(s3, bucket: str, kind: str, day: dt.date, paths, dry_run: bool = False) -> list[str]:
    """Upload files for one day; the manifest goes last, so its presence means the day is complete."""
    prefix = day_prefix(kind, day, dry_run)
    ordered = sorted(paths, key=lambda p: (Path(p).name.startswith("manifest"), Path(p).name))
    return [put(s3, bucket, prefix + Path(p).name, p) for p in ordered]


def get(s3, bucket: str, key: str, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    s3.download_file(bucket, key, str(path))
    return path


def get_first(s3, bucket: str, keys, path):
    """Download the first key that exists; return (key, path) or (None, None)."""
    for key in keys:
        if exists(s3, bucket, key):
            return key, get(s3, bucket, key, path)
    return None, None


def get_csv(s3, bucket: str, prefix: str, name: str, work, **read_kwargs):
    """Read a stored table that exists as `name.gz` (new days) or `name` (old days).
    Returns (key, DataFrame) or (None, None)."""
    import pandas as pd

    for suffix in (".gz", ""):
        key = prefix + name + suffix
        if exists(s3, bucket, key):
            return key, pd.read_csv(get(s3, bucket, key, Path(work) / (name + suffix)), **read_kwargs)
    return None, None


def list_keys(s3, bucket: str, prefix: str) -> list[str]:
    keys, token = [], None
    while True:
        kw = {"Bucket": bucket, "Prefix": prefix}
        if token:
            kw["ContinuationToken"] = token
        resp = s3.list_objects_v2(**kw)
        keys += [o["Key"] for o in resp.get("Contents", [])]
        if not resp.get("IsTruncated"):
            return sorted(keys)
        token = resp.get("NextContinuationToken")


def main(argv=None) -> int:
    """python -m eaqf.store put <kind> <YYYY-MM-DD> <file> [--dry-run]"""
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["put"])
    ap.add_argument("kind", choices=KINDS)
    ap.add_argument("day")
    ap.add_argument("file")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    key = day_prefix(a.kind, dt.date.fromisoformat(a.day), a.dry_run) + Path(a.file).name
    try:
        put(client(), os.environ["R2_BUCKET"], key, a.file)
    except AlreadyExists:
        print("exists:", key)
        return 0
    print("stored:", key)
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
