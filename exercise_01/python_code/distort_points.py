import numpy as np
import cv2
import matplotlib.pyplot as plt


def distort_points(x: np.ndarray,
                   D: np.ndarray,
                   K: np.ndarray) -> np.ndarray:
    """
    Applies lens distortion to 2D points xon the image plane.

    Args:
        x: 2d points (2xN)
        D: distortion coefficients (4x1)
        K: camera matrix (3x3)
    """
    u0 = K[0, 2]
    v0 = K[1, 2]
    camera_uv = np.array([[u0], [v0]]) # (2, 1)
    k1 = D[0]
    k2 = D[1]
    u = x[0, :].reshape(1, -1) # (1, N)
    v = x[1, :].reshape(1, -1) # (1, N)
    r_squared = (u - u0)**2 + (v - v0)**2
    coef = (1 + k1 * r_squared + k2 * r_squared**2) # (1, N)
    uv_final = coef * (x - camera_uv) + camera_uv # (2, N)

    return uv_final


