import numpy as np
import pytest
from PIL import Image

from src.preprocessing import bilateral_filter_image
from src.dataset import BilateralFilterTransform


def test_bilateral_filter_shape_preserved():
    img = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
    filtered = bilateral_filter_image(img)
    assert filtered.shape == img.shape
    assert filtered.dtype == img.dtype


def test_bilateral_filter_reduces_noise_variance():
    """On a heavily noisy image, pixel variance should decrease after filtering."""
    rng = np.random.default_rng(0)
    base = np.full((64, 64, 3), 128, dtype=np.uint8)
    noise = rng.normal(0, 40, base.shape).astype(np.int16)
    noisy = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    filtered = bilateral_filter_image(noisy, diameter=9, sigma_color=75, sigma_space=75)
    assert filtered.astype(np.float32).var() < noisy.astype(np.float32).var()


def test_bilateral_filter_rejects_wrong_dtype():
    img = np.random.rand(32, 32, 3).astype(np.float32)  # wrong dtype
    with pytest.raises(ValueError):
        bilateral_filter_image(img)


def test_bilateral_filter_rejects_wrong_shape():
    img = (np.random.rand(32, 32) * 255).astype(np.uint8)  # 2D only (grayscale)
    with pytest.raises(ValueError):
        bilateral_filter_image(img)


def test_transform_on_pil_image():
    pil_img = Image.fromarray((np.random.rand(50, 50, 3) * 255).astype(np.uint8))
    transform = BilateralFilterTransform()
    out = transform(pil_img)
    assert isinstance(out, Image.Image)
    assert out.size == pil_img.size
