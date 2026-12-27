"""Fetch only the labelled log files of AIT Log Data Set V2.0.

Each testbed is a 7-27 GB zip. The labelled text logs are a few MB of it, so
this reads the zip index over HTTP range requests and downloads only those files.

Dataset: https://doi.org/10.5281/zenodo.5789064 (licence CC BY-NC-SA 4.0).
"""
import argparse
import io
import time
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/api/records/5789064/files/{}.zip/content"
DEFAULT_TESTBEDS = ["russellmitchell", "santos", "wardbeck", "harrison"]
HEADERS = {"User-Agent": "python-urllib"}
CHUNK = 1 << 20


def _get(url, start, end, tries=6):
    """Read bytes start..end inclusive, retrying dropped connections."""
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={**HEADERS, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise RuntimeError("server ignored the range request")
                data = r.read()
                if len(data) != end - start + 1:
                    raise OSError("short read")
                return data, int(r.headers["Content-Range"].split("/")[1])
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)


class HttpFile(io.RawIOBase):
    """Seekable read-only file backed by HTTP range requests."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = _get(url, 0, 0)[1]

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0 if whence == 0 else self.pos if whence == 1 else self.size)
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size or not len(buf):
            return 0
        end = min(self.pos + min(len(buf), CHUNK), self.size) - 1
        data, _ = _get(self.url, self.pos, end)
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def wanted(name):
    # system.cpu metrics are numeric monitoring samples, not log messages.
    return name.startswith("labels/") and not name.endswith("/") and "system.cpu" not in name


def download(testbed, out_dir):
    out = (Path(out_dir) / testbed).resolve()
    with zipfile.ZipFile(io.BufferedReader(HttpFile(URL.format(testbed)), CHUNK)) as z:
        names = set(z.namelist())
        for label in sorted(filter(wanted, names)):
            for name in (label, label.replace("labels/", "gather/", 1)):
                if name not in names:
                    continue
                dest = (out / name).resolve()
                if not dest.is_relative_to(out):
                    raise ValueError(f"unsafe path in zip: {name}")
                size = z.getinfo(name).file_size
                if dest.exists() and dest.stat().st_size == size:
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(name))
                print(f"{testbed}: {name} ({size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--testbeds", nargs="+", default=DEFAULT_TESTBEDS)
    p.add_argument("--out", default=Path(__file__).resolve().parents[2] / "data" / "raw")
    a = p.parse_args()
    for t in a.testbeds:
        download(t, a.out)
