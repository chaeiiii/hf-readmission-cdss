import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))


import pandas as pd
from sklearn.calibration import calibration_curve

from run_tabpfn import m4_predictions_path

results = Path(__file__).resolve().parents[2] / "results" / "tabpfn_multimodal"
df = pd.read_csv(m4_predictions_path(results))

# 최종 모델만 선택
df = df[df["model"] == "M4_All_TabPFN"]

y_true = df["readmission_30d_unplanned"]
y_prob = df["risk_probability"]

# 5개 그룹으로 Calibration 계산
prob_true, prob_pred = calibration_curve(
    y_true,
    y_prob,
    n_bins=5,
    strategy="quantile"
)

print("평균 예측 확률:", prob_pred)
print("실제 재입원율:", prob_true)