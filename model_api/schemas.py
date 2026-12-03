from datetime import datetime
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator
)

MedicationStatus = Literal["0", "1", "Unknown", 0, 1] | None

ECGStatus = Literal[
    "explicit",
    "no_ecg",
    "uncertain",
    "unmentioned"
]

Binary = Literal[0, 1]

ManagementGroup = Literal[
    "집중관리군",
    "표준관리군"
]


class StrictModel(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        strict=True
    )


class PredictionRequest(StrictModel):

    # Metadata
    subject_id: int
    hadm_id: int
    admittime: datetime = Field(strict=False)
    prediction_time: datetime = Field(strict=False)

    # Basic information
    age: float = Field(ge=0)
    gender: Literal["F", "M"]

    # Admission history
    prior_admission_count: int = Field(ge=0)
    prior_admission_count_365d: int = Field(ge=0)
    prior_admission_count_90d: int = Field(ge=0)
    prior_admission_count_30d: int = Field(ge=0)

    days_since_last_discharge: float | None
    prior_mean_interval_days: float | None
    prior_min_interval_days: float | None
    prior_std_interval_days: float | None
    prior_interval_delta_days: float | None

    prior_hf_count: int | None = Field(ge=0)
    prior_hf_count_365d: int | None = Field(ge=0)
    prior_icu_count: int = Field(ge=0)

    last_prior_los_days: float | None
    prior_mean_los_days: float | None
    prior_max_los_days: float | None
    prior_los_delta_days: float | None

    # Comorbidities
    has_af_prior: Binary | None
    has_ihd_prior: Binary | None
    has_htn_prior: Binary | None
    has_vhd_prior: Binary | None
    has_ckd_prior: Binary | None
    has_dm_prior: Binary | None
    has_copd_prior: Binary | None

    # Laboratory measurements
    creatinine_first: float | None
    creatinine_last: float | None

    bun_first: float | None
    bun_last: float | None

    sodium_first: float | None
    sodium_last: float | None

    potassium_first: float | None
    potassium_last: float | None

    hemoglobin_first: float | None
    hemoglobin_last: float | None

    wbc_first: float | None
    wbc_last: float | None

    bicarbonate_first: float | None
    bicarbonate_last: float | None

    glucose_first: float | None
    glucose_last: float | None

    # Medication status
    rx_loop_diuretic_pre24h_enteral: MedicationStatus
    rx_beta_blocker_pre24h_enteral: MedicationStatus
    rx_acei_pre24h_enteral: MedicationStatus
    rx_arb_pre24h_enteral: MedicationStatus
    rx_mra_pre24h_enteral: MedicationStatus

    # ECG
    heart_rate: float | None
    qrs_duration: float | None
    qtc_bazett: float | None

    ecg_af_status: ECGStatus
    ecg_lbbb_status: ECGStatus
    ecg_lvh_status: ECGStatus

    # Echo
    echo_lvef: float | None
    echo_lvedd: float | None
    echo_la_dimen: float | None

    @model_validator(mode="after")
    def validate_consistency(self):

        a = self.admittime
        p = self.prediction_time

        if (a.tzinfo is None) != (p.tzinfo is None):
            raise ValueError(
                "Timestamp timezone formats must match"
            )

        if p < a:
            raise ValueError(
                "prediction_time precedes admittime"
            )

        if not (
            self.prior_admission_count_30d
            <= self.prior_admission_count_90d
            <= self.prior_admission_count_365d
            <= self.prior_admission_count
        ):
            raise ValueError(
                "Inconsistent prior admission counts"
            )

        if (
            self.prior_hf_count is not None
            and self.prior_hf_count_365d is not None
            and self.prior_hf_count_365d
            > self.prior_hf_count
        ):
            raise ValueError(
                "Inconsistent prior HF admission counts"
            )

        return self


class PredictionResponse(StrictModel):

    subject_id: int
    hadm_id: int
    prediction_time: datetime = Field(strict=False)
    model_version: str

    raw_probability: float = Field(ge=0, le=1)
    risk_probability: float = Field(ge=0, le=1)

    threshold: float = Field(ge=0, le=1)
    management_group: ManagementGroup


class RiskFactor(StrictModel):

    feature: str
    value: float | int | str | None
    shap_pp: float

    direction: Literal[
        "increase",
        "decrease"
    ]


class Explanation(StrictModel):

    method: Literal["Permutation SHAP"]

    probability_type: Literal[
        "platt_calibrated"
    ]

    base_probability: float
    unit: Literal["percentage_point"]

    risk_increasing_factors: list[RiskFactor] = Field(
        max_length=5
    )

    risk_decreasing_factors: list[RiskFactor] = Field(
        max_length=5
    )

    other_contribution_pp: float
    reconstructed_probability: float
    additivity_error: float


class PredictionWithExplanation(
    PredictionResponse
):

    explanation: Explanation
