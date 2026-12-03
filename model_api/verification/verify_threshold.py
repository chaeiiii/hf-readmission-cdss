from unittest.mock import patch
from types import SimpleNamespace
from datetime import datetime

import numpy as np

from model_api.predictor import Predictor
from model_api.config import (
    THRESHOLD,
    INTENSIVE_GROUP,
    STANDARD_GROUP
)


def main():
    predictor = Predictor.__new__(Predictor)

    request = SimpleNamespace(
        subject_id=1,
        hadm_id=1,
        prediction_time=datetime(2026, 1, 1)
    )

    cases = [
        ("Below", np.nextafter(THRESHOLD, -np.inf), STANDARD_GROUP),
        ("Equal", THRESHOLD, INTENSIVE_GROUP),
        ("Above", np.nextafter(THRESHOLD, np.inf), INTENSIVE_GROUP),
        ("Minimum", 0.0, STANDARD_GROUP),
        ("Maximum", 1.0, INTENSIVE_GROUP)
    ]

    with patch("model_api.predictor.preprocess", return_value=None):
        for name, probability, expected in cases:
            with patch.object(
                predictor,
                "predict_frame",
                return_value=(
                    np.array([probability]),
                    np.array([probability])
                )
            ):
                _, response = predictor.predict(request)

            assert response.management_group == expected
            assert response.risk_probability == probability

            print(name, ":", response.management_group, "PASS")

    print("[THRESHOLD BOUNDARY VERIFICATION] PASS")


if __name__ == "__main__":
    main()
