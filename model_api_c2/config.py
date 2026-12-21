from pathlib import Path
import json
import os

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = Path(os.environ.get(
    "HF_C2_MODEL_DIR",
    str(ROOT / "results/final_c2_48h_fp32")
))

XAI_DIR = Path(os.environ.get(
    "HF_C2_XAI_DIR",
    str(ROOT / "results/final_c2_xai_48h_01")
))

MODEL_PATH = MODEL_DIR / "model.tabpfn_fit"
CALIBRATOR_PATH = MODEL_DIR / "platt_calibrator.joblib"
CONFIG_PATH = MODEL_DIR / "final_config.json"
if "HF_C2_MODEL_DIR" not in os.environ and not CONFIG_PATH.is_file():
    CONFIG_PATH = ROOT / "final_model/configs/final_config.json"
FEATURE_ORDER_PATH = CONFIG_PATH.with_name("feature_order.csv")
BACKGROUND_PATH = XAI_DIR / "shap_background.joblib"

DEVICE = os.environ.get("HF_DEVICE", "cuda:0")

CONFIG = json.loads(CONFIG_PATH.read_text())

FEATURES = CONFIG["feature_order"]
THRESHOLD = CONFIG["individual_selection"]["threshold"]
MODEL_SHA256 = "be062355e7d9deadf85e3f20432cb93753d6ed12da7019484bf1dc1444aa745b"
CALIBRATOR_SHA256 = "5b1a09f3b0bca31eb75b1867076ce8f656037a868718d213c13d1ca31710910f"

MODEL_VERSION = CONFIG["model_version"]
CUTOFF_HOURS = CONFIG["training_cutoff_hours"]

INTENSIVE_GROUP = CONFIG["individual_selection"]["positive_group"]
STANDARD_GROUP = CONFIG["individual_selection"]["negative_group"]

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

CATEGORY_VALUES["ecg_lbbb_status"] = ["explicit", "no_ecg", "unmentioned"]

DERIVED_FEATURES = [
    "los_days",
    *MISSING_FEATURES
]

REQUEST_FEATURES = [
    c for c in FEATURES
    if c not in DERIVED_FEATURES
]

if not (len(FEATURES) == 49):
    raise RuntimeError("config.py: validation failed")
if not (len(REQUEST_FEATURES) == 32):
    raise RuntimeError("config.py: validation failed")
if not (len(DERIVED_FEATURES) == 17):
    raise RuntimeError("config.py: validation failed")
if not (len(CATEGORY_VALUES) == 9):
    raise RuntimeError("config.py: validation failed")
if not (THRESHOLD == 0.33):
    raise RuntimeError("config.py: validation failed")
