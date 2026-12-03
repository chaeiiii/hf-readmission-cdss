import os
from pathlib import Path
import argparse
import pandas as pd
import numpy as np

BASE = Path(os.environ["HF_COHORT_DIR"]).resolve()

# 기존 SQL의 약물 분류 사전
DRUG_CLASSES = {
    "loop_diuretic": [
        "furosemide", "furosemide (latex free)",
        "furosemide-heart failure", "torsemide",
        "bumetanide", "bumetan", "bumetanid"
    ],
    "acei": [
        "benazepril", "captopril", "enalapril",
        "enalapril maleate", "enalaprilat",
        "lisinopril", "moexipril", "quinapril",
        "ramipril", "trandolapril"
    ],
    "arb": [
        "atacand", "avapro", "benicar",
        "candesartan", "candesartan 8 mg tab",
        "irbesartan", "irbesartan-hydrochlorothiazide",
        "losartan potassium", "olmesartan", "valsartan"
    ],
    "arni": [
        "entresto", "sacubitril-valsartan",
        "sacubitril/valsartan(lcz696)",
        "sacubitril-valsartan (24mg-26mg)",
        "sacubitril-valsartan (49mg-51mg)",
        "sacubitril-valsartan (97mg-103mg)",
        "sacubitril"
    ],
    "beta_blocker": [
        "acebutolol", "acebutolol hcl", "atenolol",
        "bisoprolol fumarate", "carvedilol",
        "coreg", "labetalol", "metoprolol",
        "metoprolol succinate",
        "metoprolol succinate xl",
        "metoprolol tartrate",
        "metoprolol xl (toprol xl)",
        "nadolol", "nebivolol",
        "nebivolol (bystolic)", "bystolic",
        "propranolol", "propranolol la", "sotalol"
    ],
    "mra": ["spironolactone", "eplerenone"],
    "sglt2i": ["dapagliflozin", "empagliflozin"]
}

ENTERAL_ROUTES = [
    "PO", "PO/NG", "ORAL", "NG",
    "OG", "ND", "G TUBE", "J TUBE"
]

KNOWN_ROUTES = ENTERAL_ROUTES + [
    "IV", "IV DRIP", "IV BOLUS",
    "PB", "IM", "SC", "SUBCUT"
]

KEYS = ["subject_id", "hadm_id"]
HOURS = [0, 6, 12, 24, 48]

RX_COLS = [
    f"rx_{name}_pre24h_enteral"
    for name in DRUG_CLASSES
]

# 1. 원천 데이터 불러오기
raw = pd.read_csv(
    BASE / "medication_raw_with_entertime.csv"
)
reference = pd.read_csv(BASE / "medication_re.csv")

for col in [
    "admittime", "dischtime",
    "starttime", "stoptime", "entertime"
]:
    raw[col] = pd.to_datetime(
        raw[col], format="mixed"
    )

base = raw[
    KEYS + ["admittime", "dischtime"]
].drop_duplicates()

assert not base.duplicated(KEYS).any()
assert not reference.duplicated(KEYS).any()

print("[원천 데이터]")
print("전체 행:", len(raw))
print("전체 환자:", base.subject_id.nunique())
print("전체 입원:", len(base))

# 실제 처방 행만 분리
rx = raw.loc[raw["has_rx_row"].eq(1)].copy()

# 2. 약물명 및 투여 경로 정규화
rx["drug_clean"] = (
    rx["drug"].str.strip(" ").str.lower()
)

rx["route_clean"] = (
    rx["route"].fillna("").str.strip(" ").str.upper()
)

drug_map = {
    drug: cls
    for cls, drugs in DRUG_CLASSES.items()
    for drug in drugs
}

rx["drug_class"] = rx["drug_clean"].map(drug_map)

rx["is_enteral"] = rx["route_clean"].isin(
    ENTERAL_ROUTES
)

rx["route_ok"] = rx["route_clean"].isin(
    KNOWN_ROUTES
)


# 3. 기존 SQL의 집계 로직 재현
def extract_features(
    base_data,
    rx_data,
    hours,
    use_entertime=False
):

    b = base_data.copy()

    b["cutoff"] = (
        b["dischtime"]
        - pd.Timedelta(hours=hours)
    )

    # 조회 기간이 존재하는 입원만 포함
    if hours > 0:
        b = b.loc[
            b["cutoff"].gt(b["admittime"])
        ].copy()

    b["window_start"] = pd.concat(
        [
            b["admittime"],
            b["cutoff"] - pd.Timedelta(hours=24)
        ],
        axis=1
    ).max(axis=1)

    result = b.set_index(KEYS)[
        ["admittime", "dischtime", "cutoff"]
    ].copy()

    r = rx_data.drop(
        columns=["admittime", "dischtime"]
    ).merge(
        b,
        on=KEYS,
        how="inner",
        validate="many_to_one"
    )

    # V2: 예측 시점까지 등록된 처방만 사용
    if use_entertime:
        r = r.loc[
            r["entertime"].notna()
            & r["entertime"].le(r["cutoff"])
        ].copy()

    # 전체 처방 기록 존재 여부
    presence = r.groupby(KEYS).size()

    result["has_any_rx_record"] = (
        presence.reindex(
            result.index, fill_value=0
        ).gt(0).astype(int)
    )

    # 시간 정보 불확실성
    invalid_window = (
        r["admittime"].isna()
        | r["cutoff"].isna()
        | r["cutoff"].le(r["admittime"])
    )

    uncertain_time = (
        invalid_window
        | r["starttime"].isna()
        | r["stoptime"].isna()
        | r["stoptime"].le(r["starttime"])
    )

    # 조회 기간과 처방 기간의 중첩
    overlap = (
        ~uncertain_time
        & r["starttime"].lt(r["cutoff"])
        & r["stoptime"].gt(r["window_start"])
    )

    r["confirmed"] = r["is_enteral"] & overlap

    r["uncertain"] = (
        (r["is_enteral"] & uncertain_time)
        | (
            ~r["route_ok"]
            & (overlap | uncertain_time)
        )
    )

    # ACEi 예외 처리
    inv_keys = r.loc[
        r["drug_clean"].eq("inv-enalapril"),
        KEYS
    ].drop_duplicates()

    inv_index = pd.MultiIndex.from_frame(inv_keys)

    valid_window = (
        result["admittime"].notna()
        & result["cutoff"].notna()
        & result["cutoff"].gt(result["admittime"])
    )

    for cls in DRUG_CLASSES:

        target = r.loc[r["drug_class"].eq(cls)]

        grouped = target.groupby(KEYS)[
            ["confirmed", "uncertain"]
        ].any().reindex(
            result.index, fill_value=False
        )

        flag = pd.Series(
            0.0, index=result.index
        )

        flag.loc[grouped["uncertain"]] = np.nan

        if cls == "acei":
            flag.loc[
                flag.index.isin(inv_index)
            ] = np.nan

        # 확실한 양성은 불확실보다 우선
        flag.loc[grouped["confirmed"]] = 1.0

        # 처방 기록이 없거나 입원 시간이 잘못된 경우
        flag.loc[
            result["has_any_rx_record"].eq(0)
            | ~valid_window
        ] = np.nan

        result[
            f"rx_{cls}_pre24h_enteral"
        ] = flag

    return result.reset_index()


# 4. V0: 기존 SQL 결과 재현
v0 = extract_features(base, rx, hours=0)

check = v0.merge(
    reference,
    on=KEYS,
    suffixes=("_new", "_old"),
    how="outer",
    indicator=True,
    validate="one_to_one"
)

assert check["_merge"].eq("both").all()

print("\n[V0 기존 SQL 재현 검증]")

total_diff = 0

for col in ["has_any_rx_record"] + RX_COLS:

    new = check[f"{col}_new"]
    old = check[f"{col}_old"]

    same = (
        new.eq(old)
        | (new.isna() & old.isna())
    )

    diff = int((~same).sum())
    total_diff += diff

    print(f"{col}: 불일치 {diff}건")

print("전체 불일치:", total_diff)

assert total_diff == 0, "V0 재현 실패"

print("V0 재현 검증 PASS")


# 5. Train/Validation 분할 확인
parser = argparse.ArgumentParser()
parser.add_argument("--split", type=Path)
args = parser.parse_args()

if args.split is None:
    print(
        "\nV0 검증 완료. "
        "V1 실행에는 기존 분할 CSV가 필요합니다."
    )
    raise SystemExit(0)

split = pd.read_csv(args.split)

assert not split.duplicated(KEYS).any()

split["split"] = (
    split["split"].astype(str).str.lower()
)

split = split.loc[
    split["split"].isin(
        ["train", "validation", "val"]
    ),
    KEYS + ["split"]
]

analysis_base = base.merge(
    split, on=KEYS, validate="one_to_one"
)

print("\n[분석 대상]")
print(analysis_base["split"].value_counts())


# 6. V1과 V2 예측 시점별 비교
v1_results = {
    h: extract_features(
        analysis_base, rx, h,
        use_entertime=False
    )
    for h in HOURS
}

v2_results = {
    h: extract_features(
        analysis_base, rx, h,
        use_entertime=True
    )
    for h in HOURS
}

# 모델 성능 재평가용 Validation 처방 변수 저장

MODEL_RX_COLS = [
    "rx_loop_diuretic_pre24h_enteral",
    "rx_beta_blocker_pre24h_enteral",
    "rx_acei_pre24h_enteral",
    "rx_arb_pre24h_enteral",
    "rx_mra_pre24h_enteral"
]

validation_keys = split.loc[
    split["split"].isin(["validation", "val"]),
    KEYS
].copy()

assert len(validation_keys) == 1153
assert not validation_keys.duplicated(KEYS).any()

export_rows = []

for h, current in v2_results.items():

    val_rx = current.merge(
        validation_keys,
        on=KEYS,
        how="inner",
        validate="one_to_one"
    )

    val_rx = val_rx[
        KEYS + MODEL_RX_COLS
    ].copy()

    val_rx["hours"] = h

    export_rows.append(val_rx)

    print(
        f"V2 export {h}h: "
        f"{len(val_rx)}건"
    )

export_df = pd.concat(
    export_rows,
    ignore_index=True
)

assert not export_df.duplicated(
    KEYS + ["hours"]
).any()

output_rx = (
    BASE / "medication_cutoff_v2_validation.csv"
)

export_df.to_csv(
    output_rx,
    index=False,
    encoding="utf-8-sig",
    mode="w"
)

print("\n[V2 모델 평가용 데이터]")
print(export_df.groupby("hours").size())
print("저장 완료:", output_rx)

common_keys = pd.MultiIndex.from_frame(
    v1_results[48][KEYS]
)

summary = []

for h in HOURS:

    v1 = v1_results[h]
    v2 = v2_results[h]

    assert len(v1) == len(v2)

    print(f"\n[퇴원 {h}시간 전]")
    print("적용 가능 입원:", len(v2))

    compared = v1.merge(
        v2,
        on=KEYS,
        suffixes=("_v1", "_v2"),
        validate="one_to_one"
    )

    assert len(compared) == len(v1)

    for scope in ["eligible", "common"]:

        subset = compared.copy()

        if scope == "common":
            subset = subset.set_index(KEYS)
            subset = subset.loc[common_keys]
            subset = subset.reset_index()

        for col in ["has_any_rx_record"] + RX_COLS:

            old = subset[f"{col}_v1"]
            new = subset[f"{col}_v2"]

            old_state = old.map(
                {0: "0", 1: "1"}
            ).fillna("NaN")

            new_state = new.map(
                {0: "0", 1: "1"}
            ).fillna("NaN")

            changed = int(
                old_state.ne(new_state).sum()
            )

            row = {
                "hours": h,
                "scope": scope,
                "variable": col,
                "n": len(subset),

                "v1_positive": int(old.eq(1).sum()),
                "v1_negative": int(old.eq(0).sum()),
                "v1_unknown": int(old.isna().sum()),

                "v2_positive": int(new.eq(1).sum()),
                "v2_negative": int(new.eq(0).sum()),
                "v2_unknown": int(new.isna().sum()),

                "changed": changed,
                "changed_rate": (
                    changed / len(subset)
                    if len(subset) else np.nan
                )
            }

            for before in ["0", "1", "NaN"]:
                for after in ["0", "1", "NaN"]:

                    row[f"{before}_to_{after}"] = int(
                        (
                            old_state.eq(before)
                            & new_state.eq(after)
                        ).sum()
                    )

            summary.append(row)

            if scope == "eligible":
                print(f"{col}: {changed}건 변경")

summary = pd.DataFrame(summary)

print("\n[V1 대비 V2 변수 변경 건수]")

print(
    summary.loc[
        summary["scope"].eq("eligible")
    ].pivot(
        index="variable",
        columns="hours",
        values="changed"
    ).to_string()
)

print("\n[공통군 변수 변경 건수]")

print(
    summary.loc[
        summary["scope"].eq("common")
    ].pivot(
        index="variable",
        columns="hours",
        values="changed"
    ).to_string()
)

output = BASE / "medication_cutoff_v2_summary.csv"

summary.to_csv(
    output,
    index=False,
    encoding="utf-8-sig",
    mode="w"
)

print("\n저장 완료:", output)
