"""Validate CXR images before embedding extraction."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from cxr_encoder_utils import preprocess_cxr


ROOT = Path("data/cxr/images")
OUTPUT = Path("results/cxr_image")
KEYS = ["subject_id", "study_id", "dicom_id"]


def main():
    target = pd.read_csv(
        "data/cxr/cxr_image_download_list.csv"
    )

    meta = pd.read_csv(
        "data/cxr/cxr_ed_image_matches.csv",
        usecols=KEYS + ["Rows", "Columns", "ViewPosition"]
    ).drop_duplicates()

    df = target.merge(
        meta,
        on=KEYS,
        how="left",
        validate="one_to_one",
        suffixes=("", "_meta")
    )

    assert len(df) == 3654
    assert df["path"].is_unique
    assert df[["Rows", "Columns"]].notna().all().all()
    assert (df["ViewPosition"] == df["ViewPosition_meta"]).all()

    missing = sum(
        not (ROOT / p).is_file()
        for p in df["path"]
    )

    if missing:
        raise RuntimeError(
            f"Download incomplete or broken links: {missing} files"
        )

    quality_path = OUTPUT / "cxr_image_quality.csv"
    failed_path = OUTPUT / "cxr_image_quality_failed.csv"

    for p in [quality_path, failed_path]:
        if p.exists():
            raise FileExistsError(p)

    results = []

    for row in tqdm(
        df.itertuples(index=False),
        total=len(df),
        desc="CXR quality validation"
    ):
        path = ROOT / row.path

        result = {
            "subject_id": row.subject_id,
            "study_id": row.study_id,
            "dicom_id": row.dicom_id,
            "ViewPosition": row.ViewPosition,
            "path": row.path,
            "is_symlink": path.is_symlink(),
            "expected_rows": int(row.Rows),
            "expected_columns": int(row.Columns),
            "actual_rows": None,
            "actual_columns": None,
            "format": None,
            "mode": None,
            "dtype": None,
            "pixel_min": None,
            "pixel_max": None,
            "pixel_mean": None,
            "pixel_std": None,
            "size_bytes": None,
            "status": "PASS",
            "reason": ""
        }

        errors = []

        try:
            result["size_bytes"] = path.stat().st_size

            with Image.open(path) as img:
                img.verify()

            with Image.open(path) as img:
                result["format"] = img.format
                result["mode"] = img.mode
                result["actual_rows"] = img.height
                result["actual_columns"] = img.width

                image = np.asarray(img)

            result["dtype"] = str(image.dtype)
            result["pixel_min"] = float(image.min())
            result["pixel_max"] = float(image.max())
            result["pixel_mean"] = float(image.mean())
            result["pixel_std"] = float(image.std())

            if result["format"] != "JPEG":
                errors.append("invalid_format")

            if result["mode"] != "L":
                errors.append("invalid_mode")

            if image.dtype != np.uint8:
                errors.append("invalid_dtype")

            if image.ndim != 2:
                errors.append("invalid_ndim")

            if (
                result["actual_rows"] != result["expected_rows"]
                or
                result["actual_columns"] != result["expected_columns"]
            ):
                errors.append("resolution_mismatch")

            if image.min() < 0 or image.max() > 255:
                errors.append("invalid_pixel_range")

            if image.min() == image.max():
                errors.append("constant_image")

            if not errors:
                preprocess_cxr(path)

        except Exception as e:
            errors.append(
                f"{type(e).__name__}: {e}"
            )

        if errors:
            result["status"] = "FAIL"
            result["reason"] = "; ".join(errors)

        results.append(result)

    quality = pd.DataFrame(results)
    failed = quality.loc[quality["status"] == "FAIL"]

    assert len(quality) == len(df)
    assert quality["dicom_id"].is_unique

    OUTPUT.mkdir(parents=True, exist_ok=True)

    quality.to_csv(quality_path, index=False, mode="x")
    failed.to_csv(failed_path, index=False, mode="x")

    print("\n[Quality summary]")
    print("Total:", len(quality))
    print("PASS:", (quality["status"] == "PASS").sum())
    print("FAIL:", len(failed))
    print("Unique studies:", quality["study_id"].nunique())
    print("PASS studies:", quality.loc[
        quality["status"] == "PASS", "study_id"
    ].nunique())

    print("\n[Quality by source]")
    print(pd.crosstab(
        quality["is_symlink"],
        quality["status"]
    ))

    print("\n[Quality by view]")
    print(pd.crosstab(
        quality["ViewPosition"],
        quality["status"]
    ))

    print("\n[Failure reasons]")
    print(failed["reason"].value_counts())

    print("\n[Pixel statistics]")
    print(quality[
        ["pixel_min", "pixel_max", "pixel_mean", "pixel_std"]
    ].describe())

    print("\nSaved:", quality_path)
    print("Saved:", failed_path)


if __name__ == "__main__":
    main()
