"""Step 3: download every illustration's art crop, resized, to images/.

For each illustration in outputs/artworks.parquet, downloads its `art_crop`
from Scryfall's image CDN (cards.scryfall.io, which is not rate-limited like
the API), resizes it so the SHORT side is --size px (default 256, keeping the
aspect ratio, never upscaling) and saves it as images/<illustration_id>.jpg.

The download can be resumed: images that already exist are skipped, and each
file is written to a temporary name and renamed when complete, so an
interrupted run never leaves a half-written image. Failures are written to
outputs/download_failures.csv; re-run the script to retry them.

Usage (from art_tagger/, venv active, after `python -m src.build_labels`):
  python -m src.download --limit 200     # quick test
  python -m src.download                 # everything (~54k images)
"""

from __future__ import annotations

import argparse
import io
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from tqdm import tqdm

from src.paths import IMAGES, OUTPUTS

USER_AGENT = "CS5830-ArtTagger/1.0 (university coursework; resumable one-time download)"

_local = threading.local()


def session(retries: int) -> requests.Session:
    """One HTTP session (connection pool) per worker thread.

    Failed requests (connection errors, HTTP 429 and 5xx) are retried by
    urllib3 with exponential backoff (1, 2, 4, ... s), honouring the server's
    Retry-After header.
    """
    if not hasattr(_local, "s"):
        retry = Retry(total=retries, backoff_factor=1, backoff_jitter=1,
                      status_forcelist=[429, 500, 502, 503, 504], respect_retry_after_header=True)
        s = requests.Session()
        s.mount("https://", HTTPAdapter(max_retries=retry))
        s.headers.update({"User-Agent": USER_AGENT, "Accept": "image/jpeg,image/*;q=0.8"})
        _local.s = s
    return _local.s


def fetch(url: str, retries: int, timeout: float) -> bytes:
    r = session(retries).get(url, timeout=timeout)
    r.raise_for_status()  # e.g. 404: not retried
    return r.content


def resize_short_side(data: bytes, size: int) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img = img.convert("RGB")
    w, h = img.size
    scale = size / min(w, h)
    if scale < 1:
        img = img.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)
    return img


def download_one(ill_id: str, url: str, size: int, quality: int, retries: int, timeout: float) -> None:
    dest = IMAGES / f"{ill_id}.jpg"
    tmp = dest.with_suffix(".jpg.part")
    img = resize_short_side(fetch(url, retries, timeout), size)
    img.save(tmp, "JPEG", quality=quality, optimize=True)
    os.replace(tmp, dest)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8, help="concurrent downloads (keep this modest)")
    ap.add_argument("--size", type=int, default=256, help="target length of the short side, in px")
    ap.add_argument("--quality", type=int, default=90, help="JPEG quality")
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--limit", type=int, default=None, help="only the first N missing images (for testing)")
    args = ap.parse_args()

    IMAGES.mkdir(parents=True, exist_ok=True)
    for stale in IMAGES.glob("*.part"):  # left over from a killed run
        stale.unlink()

    arts = pd.read_parquet(OUTPUTS / "artworks.parquet", columns=["illustration_id", "art_crop_url"])
    have = {p.stem for p in IMAGES.glob("*.jpg")}
    todo = arts[~arts.illustration_id.isin(have)]
    print(f"{len(arts):,} illustrations: {len(arts) - len(todo):,} already downloaded, {len(todo):,} to go")
    if args.limit is not None:
        todo = todo.head(args.limit)
    if todo.empty:
        return

    failures = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(download_one, r.illustration_id, r.art_crop_url,
                        args.size, args.quality, args.retries, args.timeout): r
            for r in todo.itertuples()
        }
        with tqdm(total=len(futures), unit="img", smoothing=0.05) as bar:
            for fut in as_completed(futures):
                r = futures[fut]
                try:
                    fut.result()
                except Exception as e:  # noqa: BLE001 - log every failure and carry on
                    failures.append({"illustration_id": r.illustration_id, "url": r.art_crop_url,
                                     "error": f"{type(e).__name__}: {e}"})
                    bar.set_postfix(failed=len(failures))
                bar.update()

    fail_path = OUTPUTS / "download_failures.csv"
    pd.DataFrame(failures, columns=["illustration_id", "url", "error"]).to_csv(fail_path, index=False)
    done = len(todo) - len(failures)
    present = [IMAGES / f"{i}.jpg" for i in arts.illustration_id if (IMAGES / f"{i}.jpg").exists()]
    total = len(present)
    mb = sum(p.stat().st_size for p in present) / 2**20
    print(f"\nDownloaded {done:,} in {time.time() - t0:.0f} s; {len(failures):,} failed "
          f"(see {fail_path.name}; re-run to retry).")
    print(f"images/ now holds {total:,} of {len(arts):,} images, {mb:,.0f} MB")


if __name__ == "__main__":
    main()
