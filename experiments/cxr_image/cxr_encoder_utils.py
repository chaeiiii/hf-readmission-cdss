"""CXR preprocessing and frozen DenseNet121 encoder."""

from pathlib import Path

import numpy as np
import torch
import torchxrayvision as xrv
from PIL import Image


WEIGHTS = "densenet121-res224-chex"
IMAGE_SIZE = 224
EMBEDDING_DIM = 1024


def preprocess_cxr(image_path):
    image_path = Path(image_path)

    with Image.open(image_path) as img:
        if img.format != "JPEG":
            raise ValueError("Invalid image format")

        if img.mode != "L":
            raise ValueError("Expected grayscale image")

        image = np.array(img)

    if image.ndim != 2:
        raise ValueError("Invalid image dimensions")

    if image.dtype != np.uint8:
        raise ValueError("Expected uint8 image")

    if image.size == 0 or image.min() == image.max():
        raise ValueError("Empty or constant image")

    # Official TorchXRayVision preprocessing
    image = xrv.utils.normalize(image, 255)
    image = image[None, :, :]

    image = xrv.datasets.XRayCenterCrop()(image)

    image = xrv.datasets.XRayResizer(
        IMAGE_SIZE,
        engine="skimage"
    )(image)

    image = np.ascontiguousarray(
        image, dtype=np.float32
    )

    if image.shape != (1, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError("Invalid processed shape")

    if not np.isfinite(image).all():
        raise ValueError("Non-finite pixel values")

    if image.min() == image.max():
        raise ValueError("Constant processed image")

    return torch.from_numpy(image)


def load_encoder(device):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    model = xrv.models.DenseNet(weights=WEIGHTS)

    model.requires_grad_(False)
    model.eval()
    model.to(device)

    return model
