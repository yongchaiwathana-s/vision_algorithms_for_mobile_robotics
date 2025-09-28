import numpy as np

from distort_points import distort_points


def undistort_image_vectorized(img: np.ndarray,
                               K: np.ndarray,
                               D: np.ndarray) -> np.ndarray:

    """
    Undistorts an image using the camera matrix and distortion coefficients.

    Args:
        img: distorted image (HxW)
        K: camera matrix (3x3)
        D: distortion coefficients (4x1)

    Returns:
        und_img: undistorted image (HxW)
    """
    h, w = img.shape
    X, Y = np.meshgrid(range(1, w+1), range(1, h+1))
    px_locs = np.vstack((X.ravel(), Y.ravel())).astype(np.float32) # (2, N)

    dist_px_locs = distort_points(px_locs, D, K) # (2, N)

    x_idx = np.round(dist_px_locs[0, :]).astype(int)
    y_idx = np.round(dist_px_locs[1, :]).astype(int)

    intensity_vals = img[y_idx, x_idx]
    undimg = intensity_vals.reshape(h, w)
    return undimg