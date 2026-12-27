"""Download the CDC's NHANES files and convert each one to Parquet."""

import hashlib
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .config import BASE_URL, CYCLES, INTERIM, RAW, TABLES, file_stem

XPT_MAGIC = b"HEADER RECORD*******LIBRARY HEADER"


def download(cycle: str, table: str) -> dict:
    year, *_ = CYCLES[cycle]
    stem = file_stem(cycle, table)
    url = f"{BASE_URL}/{year}/DataFiles/{stem}.xpt"
    path = RAW / cycle / f"{stem}.xpt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    body = r.read()
                break
            except urllib.error.HTTPError:
                raise
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        # The CDC site answers a missing file with a web page and status 200.
        if not body.startswith(XPT_MAGIC):
            raise ValueError(f"{url} is not a SAS transport file")
        path.write_bytes(body)
    body = path.read_bytes()
    df = pd.read_sas(path, format="xport")
    for c in df.select_dtypes(exclude="number"):
        df[c] = df[c].map(lambda v: v.decode("latin-1").strip() if isinstance(v, bytes) else v)
    # pandas reads the SAS zero as 5.4e-79
    num = df.select_dtypes("number").columns
    df[num] = df[num].mask(df[num].abs() < 1e-70, 0.0)
    out = INTERIM / cycle / f"{table}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return {"file": stem, "cycle": cycle, "url": url, "rows": len(df),
            "sha256": hashlib.sha256(body).hexdigest()}


def main() -> None:
    jobs = [(c, t) for c in CYCLES for t in TABLES]
    with ThreadPoolExecutor(6) as pool:
        manifest = list(pool.map(lambda j: download(*j), jobs))
    (INTERIM.parent / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"{len(manifest)} files ready")


if __name__ == "__main__":
    main()
