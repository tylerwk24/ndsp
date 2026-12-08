"""Fetch the reference pairs from Zenodo. Never replace an existing recording."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def check(path, row):
    if path.stat().st_size != int(row["bytes"]):
        raise ValueError(f"Unexpected size for {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
            raise ValueError(f"Checksum mismatch for {path}")


def fetch(row, folder):
    target = folder / row["file"]
    if target.exists():
        check(target, row)
        print("Verified", target.name)
        return
    record = row["doi"].split(".")[-1]
    url = f"https://zenodo.org/records/{record}/files/{target.name}?download=1"
    partial = target.with_suffix(target.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    print(f"Downloading {target.name} ({int(row['bytes']) / 1e9:.2f} GB)", flush=True)
    if offset < int(row["bytes"]):
        headers = {"User-Agent": "NDSP/1.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        with urlopen(Request(url, headers=headers), timeout=120) as response:
            append = response.status == 206
            if append and not response.headers.get("Content-Range", "").startswith(
                f"bytes {offset}-"
            ):
                raise ValueError("Unexpected resume offset")
            with partial.open("ab" if append else "wb") as stream:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
    check(partial, row)
    if target.exists():
        raise FileExistsError(target)
    os.rename(partial, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", help="Optional recording stem, e.g. indy_20160921_01")
    args = parser.parse_args()
    with (ROOT / "configs/recordings.csv").open(encoding="utf8", newline="") as stream:
        rows = [
            r
            for r in csv.DictReader(stream)
            if not args.session or Path(r["file"]).stem == args.session
        ]
    if not rows:
        parser.error("Unknown session. See configs/recordings.csv")
    folder = ROOT / "data"
    folder.mkdir(exist_ok=True)
    for row in rows:
        fetch(row, folder)
