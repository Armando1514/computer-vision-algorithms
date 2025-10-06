"""Implementation of the Harris corner detector.

Coordinate convention:
- Images: img[row, col] or img[y, x]
- Keypoints: stored as [x, y] where x=col, y=row
- Gradients: Ix = horizontal (along x/columns), Iy = vertical (along y/rows)
"""

from typing import Tuple

import cv2
import numpy as np
from scipy import ndimage  # for the scipy.ndimage.maximum_filter
from scipy import signal  # for the scipy.signal.convolve2d function


# Harris corner detector
def extract_harris(
    img: np.ndarray, sigma: float = 1.0, k: float = 0.05, thresh: float = 1e-5
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract Harris corners from an image.

    Args:
        img (np.ndarray): Gray-scale input image of shape (H, W).
        sigma (float, optional): Gaussian kernel standard deviation. Suggested range [0.5, 2.0].
        k (float, optional): Harris detector free parameter. Suggested range [0.04, 0.06].
        thresh (float, optional): Threshold for corner strength. Suggested range [1e-6, 1e-4].

    Returns:
        Tuple[np.ndarray, np.ndarray]: Detected corners and their strength.
    """
    # Convert to float
    img = img.astype(float) / 255.0

    # 1. Compute image gradients in x and y direction
    # Note: In numpy arrays, img[row, col] = img[y, x]
    # So Ix is the gradient along columns (x), Iy along rows (y)
    # You may refer to scipy.signal.convolve2d for the convolution.
    # Do not forget to use the mode "same" to keep the image size unchanged.
    sobel_x = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.float64)

    sobel_y = np.array([
        [ 1,  2,  1],
        [ 0,  0,  0],
        [-1, -2, -1]
    ], dtype=np.float64)

    Ix = signal.convolve2d(img, sobel_x, mode="same", boundary="symm")
    Iy = signal.convolve2d(img, sobel_y, mode="same", boundary="symm")

    #local auto-correlation matrix "M"
    Ixx = ndimage.gaussian_filter(Ix * Ix, sigma=sigma)
    Ixy = ndimage.gaussian_filter(Ix * Iy, sigma=sigma)
    Iyy = ndimage.gaussian_filter(Iy * Iy, sigma=sigma)

    #harris response function 
    detA = Ixx * Iyy - Ixy * Ixy
    traceA = Ixx + Iyy
    C = detA - k * (traceA ** 2)

    # 4. Detection with threshold and non-maximum suppression
    # For the non-maximum suppression, you may refer to scipy.ndimage.maximum_filter to check a 3x3 neighborhood.
    # You may refer to np.where to find coordinates of points that fulfill some condition;
    # Please, pay attention to the order of the coordinates.
    # You may refer to np.stack to stack the coordinates to the correct output format
    thresh = thresh * C.max()
    C_max = ndimage.maximum_filter(C, size=3)
    local_max = (C == C_max)
    strong = (C > thresh)
    mask = local_max & strong

    ys, xs = np.where(mask)
    if xs.size == 0:
        corners = np.empty((0, 2), dtype=int)
    else:
        corners = np.stack([xs, ys], axis=1)

    return corners, C
