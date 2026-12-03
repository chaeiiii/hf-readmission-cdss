from pathlib import Path
import json
import os

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = Path(os.environ.get(
    "HF_MODEL_DIR",
    str(ROOT / "results/final_s5_48h_fp32")
))

XAI_DIR = Path(os.environ.get(
    "HF_XAI_DIR",
    str(ROOT / "results/final_s5_xai_48h_01")
))

MODEL_PATH = MODEL_DIR / "S5_48H_FP32.tabpfn_fit"
CALIBRATOR_PATH = MODEL_DIR / "platt_calibrator.joblib"
CONFIG_PATH = MODEL_DIR / "final_config.json"
FEATURE_ORDER_PATH = MODEL_DIR / "feature_order.csv"
BACKGROUND_PATH = XAI_DIR / "shap_background.joblib"

DEVICE = os.environ.get("HF_DEVICE", "cuda:0")

CONFIG = json.loads(CONFIG_PATH.read_text())

FEATURES = CONFIG["feature_order"]
THRESHOLD = CONFIG["individual_selection"]["threshold"]
BATCH_SELECTION_FRACTION = CONFIG["batch_selection"]["fraction"]

MODEL_VERSION = "S5_48H_FP32"
CUTOFF_HOURS = CONFIG["cutoff_hours"]

INTENSIVE_GROUP = CONFIG["management_labels"]["positive"]
STANDARD_GROUP = CONFIG["management_labels"]["negative"]

LABS = [
    "creatinine",
    "bun",
    "sodium",
    "potassium",
    "hemoglobin",
    "wbc",
    "bicarbonate",
    "glucose"
]

LAB_FEATURES = [
    f"{lab}_{period}"
    for lab in LABS
    for period in ["first", "last"]
]

MISSING_FEATURES = [
    f"{col}_missing"
    for col in LAB_FEATURES
]

MEDICATION_FEATURES = [
    "rx_loop_diuretic_pre24h_enteral",
    "rx_beta_blocker_pre24h_enteral",
    "rx_acei_pre24h_enteral",
    "rx_arb_pre24h_enteral",
    "rx_mra_pre24h_enteral"
]

ECG_STATUS_FEATURES = [
    "ecg_af_status",
    "ecg_lbbb_status",
    "ecg_lvh_status"
]

COMORBIDITY_FEATURES = [
    "has_af_prior",
    "has_ihd_prior",
    "has_htn_prior",
    "has_vhd_prior",
    "has_ckd_prior",
    "has_dm_prior",
    "has_copd_prior"
]

CATEGORY_VALUES = {
    "gender": ["F", "M"],
    **{
        c: ["0", "1", "Unknown"]
        for c in MEDICATION_FEATURES
    },
    **{
        c: [
            "explicit",
            "no_ecg",
            "uncertain",
            "unmentioned"
        ]
        for c in ECG_STATUS_FEATURES
    }
}

DERIVED_FEATURES = [
    "los_days",
    *MISSING_FEATURES
]

REQUEST_FEATURES = [
    c for c in FEATURES
    if c not in DERIVED_FEATURES
]

if not (len(FEATURES) == 72):
    raise RuntimeError("config.py: validation failed")
if not (len(REQUEST_FEATURES) == 55):
    raise RuntimeError("config.py: validation failed")
if not (len(DERIVED_FEATURES) == 17):
    raise RuntimeError("config.py: validation failed")
if not (len(CATEGORY_VALUES) == 9):
    raise RuntimeError("config.py: validation failed")
if not (THRESHOLD == 0.3294966258804802):
    raise RuntimeError("config.py: validation failed")
