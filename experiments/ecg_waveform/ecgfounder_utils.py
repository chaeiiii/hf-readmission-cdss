import sys
from pathlib import Path

import numpy as np
import torch
import wfdb

from scipy.signal import (
    medfilt,
    iirnotch,
    filtfilt,
    butter
)


ROOT = Path(__file__).resolve().parent
FOUNDER_DIR = ROOT / "ECGFounder"

sys.path.insert(0, str(FOUNDER_DIR))

from net1d import Net1D


CHECKPOINT_PATH = (
    FOUNDER_DIR
    / "checkpoint"
    / "12_lead_ECGFounder.pth"
)

TARGET_LEADS = [
    "I", "II", "III",
    "aVR", "aVL", "aVF",
    "V1", "V2", "V3",
    "V4", "V5", "V6"
]


def filter_bandpass(signal, fs=500):
    # Official ECGFounder preprocessing

    b, a = iirnotch(50, 30, fs)

    filtered_signal = np.zeros_like(signal)

    for c in range(signal.shape[0]):
        filtered_signal[c] = filtfilt(
            b, a, signal[c]
        )

    b, a = butter(
        N=4,
        Wn=[0.67, 40],
        btype="bandpass",
        fs=fs
    )

    for c in range(signal.shape[0]):
        filtered_signal[c] = filtfilt(
            b, a, filtered_signal[c]
        )

    kernel_size = int(0.4 * fs) + 1

    if kernel_size % 2 == 0:
        kernel_size += 1

    baseline = np.zeros_like(filtered_signal)

    for c in range(filtered_signal.shape[0]):
        baseline[c] = medfilt(
            filtered_signal[c],
            kernel_size=kernel_size
        )

    return filtered_signal - baseline


def preprocess_ecg(record_path):
    record = wfdb.rdrecord(str(record_path))

    signal = record.p_signal

    # Strict quality validation
    if signal.shape != (5000, 12):
        raise ValueError("Invalid signal shape")

    if record.fs != 500:
        raise ValueError("Invalid sampling rate")

    if sorted(record.sig_name) != sorted(TARGET_LEADS):
        raise ValueError("Invalid lead configuration")

    if not all(unit == "mV" for unit in record.units):
        raise ValueError("Invalid signal units")

    if not np.isfinite(signal).all():
        raise ValueError("NaN or Inf detected")

    if (np.ptp(signal, axis=0) == 0).any():
        raise ValueError("Constant lead detected")

    # (5000, 12) -> (12, 5000)
    signal = signal.T

    # Reorder leads
    indices = [
        record.sig_name.index(lead)
        for lead in TARGET_LEADS
    ]

    signal = signal[indices, :]

    # Filtering
    signal = filter_bandpass(signal, record.fs)

    if not np.isfinite(signal).all():
        raise ValueError("Invalid filtered signal")

    if (np.ptp(signal, axis=1) == 0).any():
        raise ValueError("Constant lead after filtering")

    # Global Z-score normalization
    signal = (
        signal - np.mean(signal)
    ) / (np.std(signal) + 1e-8)

    signal = signal.astype(np.float32)

    if not np.isfinite(signal).all():
        raise ValueError("Invalid preprocessed signal")

    return torch.from_numpy(signal)


def load_encoder(device):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    model = Net1D(
        in_channels=12,
        base_filters=64,
        ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
        kernel_size=16,
        stride=2,
        groups_width=16,
        n_classes=150,
        use_bn=False,
        use_do=False,
        return_features=True,
        verbose=False
    )

    with torch.serialization.safe_globals([
        (
            np._core.multiarray.scalar,
            "numpy.core.multiarray.scalar"
        ),
        np.dtype,
        np.dtypes.Float64DType,
        np.dtypes.Float32DType,
        np.dtypes.Int64DType
    ]):
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=True
        )

    model.load_state_dict(
        checkpoint["state_dict"],
        strict=True
    )

    model.requires_grad_(False)
    model.eval()
    model.to(device)

    return model
