import argparse
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from tqdm import tqdm


BASE = Path(__file__).resolve().parents[2]

CSV_PATH = BASE / "data/ecg/ecg_waveform_download_list.csv"
SAVE_DIR = BASE / "data/ecg/waveforms"
RESULT_DIR = BASE / "results/ecg_waveform"

BASE_URL = "https://physionet.org/files/mimic-iv-ecg/1.0"

EXPECTED_DAT_SIZE = 120000
MAX_ATTEMPTS = 3


def is_valid(path):
    if not path.is_file():
        return False

    if path.suffix == ".dat":
        return path.stat().st_size == EXPECTED_DAT_SIZE

    if path.suffix == ".hea":
        try:
            lines = path.read_text().splitlines()
            fields = lines[0].split()

            return (
                fields[0] == path.stem
                and int(fields[1]) == 12
                and float(fields[2]) == 500
                and int(fields[3]) == 5000
            )
        except (OSError, ValueError, IndexError):
            return False

    return False


def download_file(relative_path):
    target = SAVE_DIR / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)

    if is_valid(target):
        return

    temp = target.with_name(
        target.stem + ".part" + target.suffix
    )

    url = f"{BASE_URL}/{relative_path}"

    for attempt in range(MAX_ATTEMPTS):
        try:
            with requests.get(
                url, timeout=(15, 60), stream=True
            ) as response:
                response.raise_for_status()

                with temp.open("wb") as f:
                    for chunk in response.iter_content(65536):
                        f.write(chunk)

            # 임시 파일 검증
            if target.suffix == ".dat":
                if temp.stat().st_size != EXPECTED_DAT_SIZE:
                    raise ValueError("Invalid DAT size")
            else:
                lines = temp.read_text().splitlines()
                fields = lines[0].split()

                if not (
                    fields[0] == target.stem
                    and int(fields[1]) == 12
                    and float(fields[2]) == 500
                    and int(fields[3]) == 5000
                ):
                    raise ValueError("Invalid HEA header")

            temp.replace(target)
            return

        except Exception as e:
            temp.unlink(missing_ok=True)

            if attempt == MAX_ATTEMPTS - 1:
                raise RuntimeError(str(e)) from e

            time.sleep(2 ** (attempt + 1))


def download_record(path):
    try:
        download_file(path + ".hea")
        download_file(path + ".dat")
        return path, None

    except Exception as e:
        return path, str(e)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    df = pd.read_csv(CSV_PATH)
    paths = df["path"].drop_duplicates().tolist()

    if args.limit is not None:
        paths = paths[:args.limit]

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    failures = []
    start = time.perf_counter()

    with ThreadPoolExecutor(
        max_workers=args.workers
    ) as executor:

        futures = [
            executor.submit(download_record, path)
            for path in paths
        ]

        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="ECG download",
            unit="record"
        ):
            path, error = future.result()

            if error is not None:
                failures.append({
                    "path": path,
                    "error": error
                })

    elapsed = time.perf_counter() - start

    mode = "test" if args.limit is not None else "full"

    pd.DataFrame(
        failures,
        columns=["path", "error"]
    ).to_csv(
        RESULT_DIR / f"download_failures_{mode}.csv",
        index=False
    )

    print("\n[Download summary]")
    print(f"Total: {len(paths)}")
    print(f"Success: {len(paths) - len(failures)}")
    print(f"Failed: {len(failures)}")
    print(f"Elapsed: {elapsed:.2f} seconds")


if __name__ == "__main__":
    main()
