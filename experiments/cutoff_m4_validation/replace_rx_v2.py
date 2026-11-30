from pathlib import Path
import shutil
import pandas as pd
import numpy as np

BASE = Path(__file__).resolve().parents[2]

OLD = (
    BASE / "results/deep_learning/comparison"
    / "cutoff_m4_validation_20261126_01"
)

NEW = (
    BASE / "results/deep_learning/comparison"
    / "cutoff_m4_validation_v2_rx_20261127_01"
)

HOURS = [0, 6, 12, 24, 48]

EXPECTED = {
    0: 1153,
    6: 1153,
    12: 1147,
    24: 1080,
    48: 926
}

RX_COLS = [
    "rx_loop_diuretic_pre24h_enteral",
    "rx_beta_blocker_pre24h_enteral",
    "rx_acei_pre24h_enteral",
    "rx_arb_pre24h_enteral",
    "rx_mra_pre24h_enteral"
]

# 1. V2 처방 데이터 불러오기
rx = pd.read_csv(
    BASE / "medication_cutoff_v2_validation.csv"
)

assert len(rx) == 5459

assert not rx.duplicated(
    ["subject_id", "hadm_id", "hours"]
).any()

assert not rx.duplicated(
    ["hadm_id", "hours"]
).any()

assert set(rx["hours"]) == set(HOURS)

for col in RX_COLS:
    assert rx[col].dropna().isin([0, 1]).all()

print("[V2 처방 데이터]")
print(rx.groupby("hours").size())

# 2. 기존 Validation 환자 키 확인
from score_cutoffs import validation

val = validation()

assert val.index.is_unique
assert len(val) == 1153

assert rx["hadm_id"].isin(val.index).all()

assert rx["subject_id"].eq(
    rx["hadm_id"].map(val["subject_id"])
).all()

# 3. 시점별 입력값 교체
prepared = {}
audit = []

for h in HOURS:

    current = rx.loc[
        rx["hours"].eq(h)
    ].set_index("hadm_id")

    assert len(current) == EXPECTED[h]

    for mode in ["stored", "measured"]:

        old = pd.read_parquet(
            OLD / "updates"
            / f"{mode}_{h}.parquet"
        )

        assert old.index.is_unique

        # 입원 ID까지 정확히 일치하는지 검증
        assert set(old.index) == set(current.index), (
            mode, h, "입원 ID 불일치"
        )

        assert len(old) == EXPECTED[h]
        assert set(RX_COLS).issubset(old.columns)

        updated = old.copy()

        for col in RX_COLS:

            before = old[col]

            after = current[col].reindex(
                old.index
            ).astype(float)

            same = (
                before.eq(after)
                | (before.isna() & after.isna())
            )

            updated[col] = after

            audit.append({
                "mode": mode,
                "hours": h,
                "variable": col,
                "n": len(old),
                "changed": int((~same).sum()),
                "old_unknown": int(before.isna().sum()),
                "new_unknown": int(after.isna().sum())
            })

        # 처방 이외 변수 변경 금지
        pd.testing.assert_frame_equal(
            old.drop(columns=RX_COLS),
            updated.drop(columns=RX_COLS)
        )

        assert updated.columns.equals(
            old.columns
        )

        assert updated.index.equals(
            old.index
        )

        # 0h에서 기존 학습 처방값과 일치 확인
        if h == 0:

            for col in RX_COLS:

                ref = pd.to_numeric(
                    val.loc[updated.index, col],
                    errors="raise"
                )

                assert np.isclose(
                    updated[col].to_numpy(dtype=float),
                    ref.to_numpy(dtype=float),
                    equal_nan=True
                ).all(), (mode, col)

        prepared[(mode, h)] = updated

        print(
            f"{mode} {h}h: "
            f"{len(updated)}건 검증 PASS"
        )

# 4. 새 실험 폴더 생성
# 기존 실험 결과 덮어쓰기 방지
NEW.mkdir(parents=True, exist_ok=False)

target = NEW / "updates"
target.mkdir()

# 5. 수정된 입력 데이터 저장
for (mode, h), updated in prepared.items():

    updated.to_parquet(
        target / f"{mode}_{h}.parquet"
    )

# 기존 replay 결과 유지
for name in [
    "historical_inputs.parquet",
    "replay_predictions.parquet",
    "replay_check.json",
    "metrics_replay.csv"
]:
    shutil.copy2(
        OLD / name,
        NEW / name
    )

# 6. 처방 변수 변경 기록 저장
audit = pd.DataFrame(audit)

audit.to_csv(
    NEW / "rx_replacement_audit.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n[처방 변수 변경 건수]")

print(
    audit.pivot(
        index=["mode", "variable"],
        columns="hours",
        values="changed"
    ).to_string()
)

print("\n기존 입원 ID 일치 PASS")
print("처방 이외 변수 변경 없음 PASS")
print("0h 기존 학습 처방값 일치 PASS")
print("V2 처방 변수 교체 완료")
print("저장 경로:", NEW)
