"""??? ???? ?? ?? ??? ?? ? ??."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "readmission_30d_unplanned"
PATIENT_ID = "subject_id"
ADMISSION_ID = "hadm_id"
SEED = 42


def load_data(path: str | Path) -> pd.DataFrame:
    """Read an authorized local copy and check minimum cohort integrity."""
    df = pd.read_csv(path, parse_dates=["admittime", "dischtime"])
    required = {PATIENT_ID, ADMISSION_ID, TARGET}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"필수 컬럼 누락: {sorted(missing)}")
    if df[[PATIENT_ID, ADMISSION_ID, TARGET]].isna().any().any():
        raise ValueError("식별자 또는 레이블 결측 발생")
    if df[ADMISSION_ID].duplicated().any():
        raise ValueError("hadm_id 중복 발생")
    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("레이블은 0 또는 1이어야 합니다")
    return df


def split_by_patient(
    df: pd.DataFrame, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Exact group-stratified 70/15/15 split used in A's EDA notebook.

    Stratification is on per-patient max(label), not each admission label.
    """
    if df[[PATIENT_ID, ADMISSION_ID, TARGET]].isna().any().any():
        raise ValueError("식별자 또는 레이블에 결측값이 있습니다")
    if not df[ADMISSION_ID].is_unique:
        raise ValueError("hadm_id 중복이 있습니다")

    patient_label = df.groupby(PATIENT_ID)[TARGET].max()
    patient_ids = patient_label.index.to_numpy()
    train_ids, remaining_ids = train_test_split(
        patient_ids, train_size=0.70, random_state=seed,
        stratify=patient_label.to_numpy(),
    )
    val_ids, test_ids = train_test_split(
        remaining_ids, train_size=0.50, random_state=seed,
        stratify=patient_label.loc[remaining_ids].to_numpy(),
    )
    result = (
        df.loc[df[PATIENT_ID].isin(train_ids)].copy(),
        df.loc[df[PATIENT_ID].isin(val_ids)].copy(),
        df.loc[df[PATIENT_ID].isin(test_ids)].copy(),
    )
    validate_split(df, *result)
    return result


def validate_split(
    original: pd.DataFrame, train_df: pd.DataFrame,
    val_df: pd.DataFrame, test_df: pd.DataFrame,
) -> pd.DataFrame:
    """Fail if missing/overlapping patients, admissions, or label counts."""
    frames = (train_df, val_df, test_df)
    patient_sets = [set(s[PATIENT_ID]) for s in frames]
    admission_sets = [set(s[ADMISSION_ID]) for s in frames]
    for i in range(3):
        for j in range(i + 1, 3):
            assert patient_sets[i].isdisjoint(patient_sets[j]), "환자 중복 발생"
            assert admission_sets[i].isdisjoint(admission_sets[j]), "입원 중복 발생"
    assert set.union(*patient_sets) == set(original[PATIENT_ID]), "환자 누락 발생"
    assert set.union(*admission_sets) == set(original[ADMISSION_ID]), "입원 누락 발생"
    assert sum(len(s) for s in frames) == len(original), "행 수 불일치"
    assert sum(int(s[TARGET].sum()) for s in frames) == int(original[TARGET].sum()), "레이블 합계 불일치"
    return pd.DataFrame([
        {
            "구분": name,
            "환자 수": s[PATIENT_ID].nunique(),
            "입원 수": len(s),
            "재입원": int(s[TARGET].sum()),
            "재입원율(%)": round(100 * s[TARGET].mean(), 2),
        }
        for name, s in zip(("Train", "Validation", "Test"), frames)
    ])
