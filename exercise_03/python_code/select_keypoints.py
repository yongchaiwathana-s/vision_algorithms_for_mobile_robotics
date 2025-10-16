import numpy as np


def selectKeypoints(scores, num, r):
    """
    Selects the num best scores as keypoints and performs non-maximum supression of a (2r + 1)*(2r + 1) box around
    the current maximum.
    """
    pass
    # TODO: Your code here
    keypoints = np.zeros((2, num), dtype=int)
    scores_copy = scores.copy()
    for i in range(num):    
        # Find the index of the maximum score
        idx = np.unravel_index(np.argmax(scores_copy, axis=None), scores_copy.shape)
        keypoints[:, i] = idx
        # Suppress the neighborhood
        x_min = max(0, idx[0] - r)
        x_max = min(scores_copy.shape[0], idx[0] + r + 1)
        y_min = max(0, idx[1] - r)
        y_max = min(scores_copy.shape[1], idx[1] + r + 1)

        scores_copy[x_min:x_max, y_min:y_max] = 0

    return keypoints
