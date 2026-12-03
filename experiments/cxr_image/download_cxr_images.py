import tempfile
import os
import subprocess
"""Download selected MIMIC-CXR-JPG images."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from getpass import getpass
import argparse
import time

import pandas as pd

from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]

LIST = ROOT / "data/cxr/cxr_image_download_list.csv"
DEST = ROOT / "data/cxr/images"
OUT = ROOT / "results/cxr_image"

BASE_URL = (
    "https://physionet.org/files/mimic-cxr-jpg/2.1.0/"
)

RETRIES = 3


def valid_image(path):
    if not path.is_file():
        return False

    try:
        with Image.open(path) as img:
            if img.format != "JPEG":
                return False
            img.verify()

        with Image.open(path) as img:
            img.load()
            return img.width > 0 and img.height > 0

    except Exception:
        return False


def download_image(path, auth):
    target = DEST / path

    if valid_image(target):
        return path, "skipped", ""

    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".jpg.part")

    username, password = auth

    for attempt in range(RETRIES):
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                config_path = Path(tmpdir) / "wgetrc"

                with config_path.open("x", encoding="utf-8") as f:
                    config_path.chmod(0o600)
                    f.write(f"http_user = {username}\n")
                    f.write(f"http_password = {password}\n")

                result = subprocess.run(
                    [
                        "wget",
                        "--config", str(config_path),
                        "--timeout=60",
                        "--tries=1",
                        "-O", str(temp),
                        BASE_URL + path,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=300,
                )

            if result.returncode != 0:
                raise RuntimeError(
                    f"wget exit code: {result.returncode}"
                )

            if not valid_image(temp):
                raise ValueError("Invalid JPEG")

            temp.replace(target)

            return path, "downloaded", ""

        except Exception as exc:
            temp.unlink(missing_ok=True)
            error = str(exc)

            if attempt < RETRIES - 1:
                time.sleep(2 ** attempt)

    return path, "failed", error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    df = pd.read_csv(LIST)

    assert len(df) == 3654
    assert df["path"].notna().all()
    assert df["path"].is_unique

    if args.limit is not None:
        df = df.head(args.limit)

    paths = df["path"].tolist()

    DEST.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    username = input("PhysioNet username: ").strip()
    password = getpass("PhysioNet password: ")
    auth = (username, password)

    print("\n[Download settings]")
    print("Target images:", len(paths))
    print("Workers:", args.workers)
    print("Destination:", DEST)

    # Check authentication and first image path
    first_path, status, error = download_image(
        paths[0], auth
    )

    if status == "failed":
        raise RuntimeError(
            f"Initial download failed: {error}"
        )

    results = [(first_path, status, error)]
    start = time.perf_counter()

    with ThreadPoolExecutor(
        max_workers=args.workers
    ) as executor:

        futures = [
            executor.submit(download_image, path, auth)
            for path in paths[1:]
        ]

        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="CXR download",
        ):
            results.append(future.result())

    result = pd.DataFrame(
        results,
        columns=["path", "status", "error"],
    )

    failed = result[result["status"] == "failed"]

    suffix = "test" if args.limit else "full"

    result.to_csv(
        OUT / f"cxr_download_status_{suffix}.csv",
        index=False,
    )

    failed.to_csv(
        OUT / f"cxr_download_failures_{suffix}.csv",
        index=False,
    )

    print("\n[Download summary]")
    print("Target:", len(paths))
    print("Downloaded:", result["status"].eq("downloaded").sum())
    print("Skipped:", result["status"].eq("skipped").sum())
    print("Failed:", len(failed))

    size = sum(
        (DEST / path).stat().st_size
        for path in paths
        if (DEST / path).is_file()
    )

    print("Total size (MB):", round(size / 1024**2, 2))
    print("Elapsed seconds:", round(
        time.perf_counter() - start, 2
    ))

    if len(failed):
        raise RuntimeError("Some images failed to download")


if __name__ == "__main__":
    main()
