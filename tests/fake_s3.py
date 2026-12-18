"""In-memory stand-in for the boto3 client calls used by eaqf.store."""
import datetime as dt
from pathlib import Path


class FakeS3:
    def __init__(self):
        self.objects, self.times, self.puts = {}, {}, 0

    def head_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            from botocore.exceptions import ClientError
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {"LastModified": self.times[(Bucket, Key)]}

    def upload_file(self, path, bucket, key):
        self.objects[(bucket, key)] = Path(path).read_bytes()
        self.times[(bucket, key)] = dt.datetime.now(dt.timezone.utc)
        self.puts += 1

    def download_file(self, bucket, key, path):
        Path(path).write_bytes(self.objects[(bucket, key)])

    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None):
        keys = sorted(k for b, k in self.objects if b == Bucket and k.startswith(Prefix))
        return {"Contents": [{"Key": k} for k in keys], "IsTruncated": False}

    def delete_objects(self, Bucket, Delete):
        for o in Delete["Objects"]:
            self.objects.pop((Bucket, o["Key"]), None)
            self.times.pop((Bucket, o["Key"]), None)
        return {}

    def put_bytes(self, bucket, key, data, when=None):
        self.objects[(bucket, key)] = data
        self.times[(bucket, key)] = when or dt.datetime.now(dt.timezone.utc)

    def keys(self, bucket="b"):
        return sorted(k for b, k in self.objects if b == bucket)
