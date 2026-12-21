import joblib
import numpy as np
import pandas as pd
import shap

from .config import (
    BACKGROUND_PATH,
    FEATURES,
    CATEGORY_VALUES
)

from .schemas import Explanation, RiskFactor


class Explainer:

    def __init__(self, predictor):

        self.predictor = predictor

        obj = joblib.load(BACKGROUND_PATH)

        self.background = obj["background"]
        self.categories = obj["categories"]
        self.seed = obj["seed"]
        self.max_evals = obj["max_evals"]

        if not (obj["features"] == FEATURES):
            raise RuntimeError("explainer.py: validation failed")
        if not (obj["source_split"] == "train"):
            raise RuntimeError("explainer.py: validation failed")
        if not (self.background.shape == (8, len(FEATURES))):
            raise RuntimeError("explainer.py: validation failed")
        if not (self.categories == CATEGORY_VALUES):
            raise RuntimeError("explainer.py: validation failed")
        if not (self.seed == 42):
            raise RuntimeError("explainer.py: validation failed")
        if not (self.max_evals == 495):
            raise RuntimeError("explainer.py: validation failed")

    def encode(self, frame):

        result = np.empty(
            (len(frame), len(FEATURES)),
            dtype=np.float64
        )

        for i, col in enumerate(FEATURES):

            if col in self.categories:

                mapping = {
                    value: j
                    for j, value in enumerate(
                        self.categories[col]
                    )
                }

                result[:, i] = (
                    frame[col].astype(str)
                    .map(mapping)
                    .to_numpy(dtype=float)
                )

                if not (np.isfinite(result[:, i]).all()):
                    raise RuntimeError("explainer.py: validation failed")

            else:

                result[:, i] = pd.to_numeric(
                    frame[col],
                    errors="raise"
                ).to_numpy(dtype=float)

        return result

    def decode(self, values):

        values = np.asarray(
            values,
            dtype=np.float64
        )

        if values.ndim == 1:
            values = values.reshape(1, -1)

        frame = pd.DataFrame(
            values,
            columns=FEATURES
        )

        for col, categories in self.categories.items():

            codes = frame[col].to_numpy()

            if not (np.isfinite(codes).all()):
                raise RuntimeError("explainer.py: validation failed")
            if not (np.equal(codes, np.floor(codes)).all()):
                raise RuntimeError("explainer.py: validation failed")

            codes = codes.astype(int)

            if not (codes.min() >= 0):
                raise RuntimeError("explainer.py: validation failed")
            if not (codes.max() < len(categories)):
                raise RuntimeError("explainer.py: validation failed")

            frame[col] = [
                categories[i] for i in codes
            ]

        return frame[FEATURES]

    def predict_encoded(self, values):

        frame = self.decode(values)

        _, calibrated = self.predictor.predict_frame(
            frame
        )

        return calibrated

    @staticmethod
    def json_value(value):

        if pd.isna(value):
            return None

        if isinstance(value, np.generic):
            return value.item()

        return value

    def explain(self, frame, probability):

        z = self.encode(frame)

        # Serialize SHAP requests sharing one GPU model.
        with self.predictor.lock:

            masker = shap.maskers.Independent(
                self.background,
                max_samples=8
            )

            explainer = shap.PermutationExplainer(
                self.predict_encoded,
                masker,
                feature_names=FEATURES,
                seed=self.seed
            )

            result = explainer(
                z,
                max_evals=self.max_evals,
                batch_size=128,
                silent=True
            )

            explained_probability = float(
                self.predict_encoded(z)[0]
            )

        values = np.asarray(
            result.values
        ).reshape(-1)

        base = float(
            np.asarray(result.base_values)
            .reshape(-1)[0]
        )

        if not (len(values) == len(FEATURES)):
            raise RuntimeError("explainer.py: validation failed")
        if not (np.isfinite(values).all()):
            raise RuntimeError("explainer.py: validation failed")

        reconstructed = float(
            base + values.sum()
        )

        if not np.isfinite([
            base, reconstructed, probability,
            explained_probability
        ]).all():
            raise ValueError("Non-finite SHAP probability")

        error = abs(
            reconstructed - probability
        )

        if abs(explained_probability - probability) > 1e-5:
            raise ValueError(
                "SHAP prediction mismatch"
            )

        if error > 1e-5:
            raise ValueError(
                "SHAP additivity check failed"
            )

        factors = []

        for i, col in enumerate(FEATURES):

            contribution = float(values[i])

            if contribution == 0:
                continue

            value = self.json_value(frame.iloc[0][col])
            if value is None or col.endswith("_missing"):
                continue

            factors.append(
                RiskFactor(
                    feature=col,
                    value=value,
                    shap_pp=contribution * 100,
                    direction=(
                        "increase"
                        if contribution > 0
                        else "decrease"
                    )
                )
            )

        increases = sorted(
            [
                f for f in factors
                if f.direction == "increase"
            ],
            key=lambda f: -f.shap_pp
        )[:5]

        decreases = sorted(
            [
                f for f in factors
                if f.direction == "decrease"
            ],
            key=lambda f: f.shap_pp
        )[:5]

        shown = sum(
            f.shap_pp
            for f in increases + decreases
        )

        return Explanation(
            method="Permutation SHAP",
            probability_type="platt_calibrated",
            base_probability=base,
            unit="percentage_point",
            risk_increasing_factors=increases,
            risk_decreasing_factors=decreases,
            other_contribution_pp=float(
                values.sum() * 100 - shown
            ),
            reconstructed_probability=reconstructed,
            additivity_error=error
        )
