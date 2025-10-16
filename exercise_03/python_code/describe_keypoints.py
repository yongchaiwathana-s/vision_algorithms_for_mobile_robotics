import numpy as np


def describeKeypoints(img, keypoints, r):
    """
    Returns a (2r+1)^2 xN matrix of image patch vectors based on image img and a 2xN matrix containing the keypoint
    coordinates. r is the patch "radius".
    """

    # TODO: Your code here
    num_keypoints = keypoints.shape[1]
    patch_size = 2 * r + 1
    descriptors = np.zeros((patch_size * patch_size, num_keypoints))
    padded_img = np.pad(img, ((r, r), (r, r)), mode='constant', constant_values=0)
    keypoints += r  # adjust keypoint coordinates due to padding
    for i in range(num_keypoints):
        x, y = keypoints[:, i]
        patch = padded_img[x - r:x + r + 1, y - r:y + r + 1]
        descriptors[:, i] = patch.flatten()
    
    return descriptors


