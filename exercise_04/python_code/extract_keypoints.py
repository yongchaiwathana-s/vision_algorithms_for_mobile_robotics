import cv2
import numpy as np
import scipy

def extractKeypoints(diff_of_gaussians, contrast_threshold):
    # returns the keypoint locations
    # TODO: Your code here
    num_octaves = len(diff_of_gaussians)
    keypoints = []

    # 3x3x3 footprint but exclude the center so we compare to neighbors only
    # find local extrema along each octave
    footprint = np.ones((3, 3, 3), dtype=bool)
    footprint[1, 1, 1] = False

    for i in range(num_octaves):
        dog_volume = diff_of_gaussians[i]

        # compute the maximum of the 26 neighbors for each voxel
        neighbor_max = scipy.ndimage.maximum_filter(
            dog_volume,
            footprint=footprint,
            mode='constant',
            cval=-np.inf
            )
        local_max_mask = dog_volume > neighbor_max

        # Detect minima
        neighbor_min = scipy.ndimage.minimum_filter(
             dog_volume, 
             footprint=footprint, 
             mode='constant', 
             cval=np.inf
             )
        local_min_mask = dog_volume < neighbor_min

        # Combine both
        extrema_mask = local_max_mask | local_min_mask

        # discard the lowest and highest scale layers
        extrema_mask[0, :, :] = False
        extrema_mask[-1, :, :] = False

        # optionally discard border pixels (1-pixel border)
        extrema_mask[:, 0, :] = False
        extrema_mask[:, -1, :] = False
        extrema_mask[:, :, 0] = False
        extrema_mask[:, :, -1] = False

        # optionally apply a contrast threshold on absolute DoG magnitude
        # (useful to remove low-contrast keypoints)
        if contrast_threshold is not None:
            extrema_mask &= (np.abs(dog_volume) >= contrast_threshold)

        # collect coordinates (scale, y, x)
        coords = np.argwhere(extrema_mask)
        for s, y, x in coords:
            keypoints.append((i, s, int(y), int(x)))

    return keypoints



