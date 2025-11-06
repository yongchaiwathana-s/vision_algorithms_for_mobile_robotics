import numpy as np
import multiprocessing
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist


def getDisparity(left_img, right_img, patch_radius, min_disp, max_disp):
    """
    left_img and right_img are both H x W and you should return a H x W matrix containing the disparity d for
    each pixel of left_img. Set disp_img to 0 for pixels where the SSD and/or d is not defined, and for
    d estimates rejected in Part 2. patch_radius specifies the SSD patch and each valid d should satisfy
    min_disp <= d <= max_disp.
    """
    # TODO: Your code here

    H, W = left_img.shape
    # filled with infinity
    ssd_volume = np.full((H, W, max_disp - min_disp + 1), np.inf) 

    for y in range(H):
        if y - patch_radius < 0 or y + patch_radius >= H:
            continue
        for x in range(W):
            if x - patch_radius < 0 or x + patch_radius >= W:
                continue
            left_patch = left_img[y - patch_radius:y + patch_radius + 1,
                                  x - patch_radius:x + patch_radius + 1].flatten()
            for d in range(min_disp, max_disp + 1):
                xr_center = x - d
                if xr_center - patch_radius < 0 or xr_center + patch_radius >= W:
                    continue
                right_patch = right_img[y - patch_radius:y + patch_radius + 1,
                                        xr_center - patch_radius:xr_center + patch_radius + 1].flatten()
                ssd = np.sum((left_patch - right_patch) ** 2)
                ssd_volume[y, x, d - min_disp] = ssd

    argmin = np.argmin(ssd_volume, axis=2) # shape (H, W)
    disp_img = argmin + min_disp
    disp_img[ssd_volume.min(axis=2) == np.inf] = 0

    return disp_img


