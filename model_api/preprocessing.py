import numpy as np
import pandas as pd

from .config import (
    FEATURES,
    REQUEST_FEATURES,
    LAB_FEATURES,
    CATEGORY_VALUES,
    COMORBIDITY_FEATURES
)

from .schemas import PredictionRequest


def preprocess(
    request: PredictionRequest
) -> pd.DataFrame:

    values = request.model_dump()

    row = {
        c: values[c]
        for c in REQUEST_FEATURES
    }

    # LOS available at prediction time
    delta = (
        request.prediction_time
        - request.admittime
    )

    row["los_days"] = (
        delta.total_seconds() / 86400
    )

    # Laboratory missing indicators
    for col in LAB_FEATURES:

        value = row[col]

        row[f"{col}_missing"] = int(
            value is None
        )

    # Existing comorbidity handling
    for col in COMORBIDITY_FEATURES:

        if row[col] is None:
            row[col] = 0

    # Numeric and categorical conversion
    for col in FEATURES:

        value = row[col]

        if col in CATEGORY_VALUES:

            if col.startswith("rx_"):
                value = "Unknown" if value is None else str(value)

            if value not in CATEGORY_VALUES[col]:
                raise ValueError(
                    f"Invalid category: {col}"
                )

            row[col] = str(value)

        else:

            row[col] = (
                np.nan
                if value is None
                else float(value)
            )

    frame = pd.DataFrame(
        [row],
        columns=FEATURES
    )

    if not (frame.shape == (1, 72)):
        raise RuntimeError("preprocessing.py: validation failed")
    if not (frame.columns.tolist() == FEATURES):
        raise RuntimeError("preprocessing.py: validation failed")

    numeric = frame.select_dtypes(
        include="number"
    ).to_numpy(dtype=float)

    if np.isinf(numeric).any():
        raise ValueError(
            "Infinite numeric values are not allowed"
        )

    return frame
