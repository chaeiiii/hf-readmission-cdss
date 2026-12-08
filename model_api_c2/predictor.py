import hashlib
from threading import RLock

import joblib
import numpy as np
import torch

from tabpfn.model_loading import (
    load_fitted_tabpfn_model
)

from .config import (
    CONFIG,
    MODEL_SHA256,
    CALIBRATOR_SHA256,
    MODEL_PATH,
    CALIBRATOR_PATH,
    DEVICE,
    FEATURES,
    THRESHOLD,
    MODEL_VERSION,
    INTENSIVE_GROUP,
    STANDARD_GROUP
)

from .schemas import (
    PredictionRequest,
    PredictionResponse
)

from .preprocessing import preprocess


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


class Predictor:

    def __init__(self):

        if not (sha256(MODEL_PATH) == MODEL_SHA256):
            raise RuntimeError("predictor.py: validation failed")
        if not (sha256(CALIBRATOR_PATH) == CALIBRATOR_SHA256):
            raise RuntimeError("predictor.py: validation failed")

        self.lock = RLock()

        self.model = load_fitted_tabpfn_model(
            MODEL_PATH,
            device=DEVICE
        )

        obj = joblib.load(CALIBRATOR_PATH)

        self.calibrator = obj["calibrator"]
        self.epsilon = obj["epsilon"]

        self.positive = list(
            self.model.classes_
        ).index(1)

        if not (self.model.n_estimators == 4):
            raise RuntimeError("predictor.py: validation failed")
        if not (self.model.inference_precision == torch.float32):
            raise RuntimeError("predictor.py: validation failed")
        if not (len(FEATURES) == 49):
            raise RuntimeError("predictor.py: validation failed")

    def predict_frame(self, frame):

        if frame.columns.tolist() != FEATURES:
            raise ValueError("Invalid feature order")

        with self.lock:

            raw = self.model.predict_proba(
                frame
            )[:, self.positive].astype(np.float64)

            clipped = np.clip(
                raw,
                self.epsilon,
                1 - self.epsilon
            )

            logits = np.log(
                clipped / (1 - clipped)
            ).reshape(-1, 1)

            calibrated = self.calibrator.predict_proba(
                logits
            )[:, 1]

        if not np.isfinite(raw).all():
            raise ValueError("Invalid raw probability")

        if not np.isfinite(calibrated).all():
            raise ValueError("Invalid calibrated probability")

        return raw, calibrated

    def predict(self, request: PredictionRequest):

        frame = preprocess(request)

        raw, calibrated = self.predict_frame(frame)

        probability = float(calibrated[0])

        response = PredictionResponse(
            subject_id=request.subject_id,
            hadm_id=request.hadm_id,
            prediction_time=request.prediction_time,
            model_version=MODEL_VERSION,
            raw_probability=float(raw[0]),
            risk_probability=probability,
            threshold=THRESHOLD,
            management_group=(
                INTENSIVE_GROUP
                if probability >= THRESHOLD
                else STANDARD_GROUP
            )
        )

        return frame, response
