"""
Image preprocessing module: Bilateral Filter.

Why Bilateral Filter?
    Unlike a simple Gaussian filter, which weights all neighboring pixels
    equally (and blurs edges along with noise), the Bilateral Filter
    considers two criteria at once:
        1) spatial distance between pixels (like a normal Gaussian)
        2) similarity of pixel intensity/color (intensity similarity)

    Result: noise in flat regions is removed, while edges and structural
    details (which matter a lot for anomaly detection, since anomalies
    often show up as unusual edges/texture) are preserved. This is a
    property that a plain denoising filter does not guarantee to the
    same extent.

"""
import numpy as np
import cv2


def bilateral_filter_image(
    image: np.ndarray,
    diameter: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> np.ndarray:
    """
    Apply a Bilateral Filter to an RGB image (numpy array, dtype=uint8, shape HxWx3).

    Parameters:
        diameter    : diameter of the pixel neighborhood used by the filter.
        sigma_color : the larger this is, the more different colors get
                      mixed together (stronger filtering, less edge preservation).
        sigma_space : the larger this is, the more distant pixels influence
                      each other.

    Returns: the filtered image with the same shape and dtype as the input.
    """
    if image.dtype != np.uint8:
        raise ValueError("Input must be a uint8 array (values 0-255).")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Input must be an RGB image with shape (H, W, 3).")

    return cv2.bilateralFilter(image, d=diameter, sigmaColor=sigma_color, sigmaSpace=sigma_space)
