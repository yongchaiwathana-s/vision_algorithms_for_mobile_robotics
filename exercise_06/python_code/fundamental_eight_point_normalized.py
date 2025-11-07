import numpy as np

from fundamental_eight_point import fundamentalEightPoint
from normalise_2D_pts import normalise2DPts

def _check_norm(pts_tilde):
    xe = pts_tilde[0]/pts_tilde[2]; ye = pts_tilde[1]/pts_tilde[2]
    c = np.array([xe.mean(), ye.mean()])
    md = np.mean(np.sqrt((xe-c[0])**2 + (ye-c[1])**2))
    return c, md

def fundamentalEightPointNormalized(p1, p2):
    """ Normalized Version of the 8 Point algorith
     Input: point correspondences
      - p1 np.ndarray(3,N): homogeneous coordinates of 2-D points in image 1
      - p2 np.ndarray(3,N): homogeneous coordinates of 2-D points in image 2

     Output:
      - F np.ndarray(3,3) : fundamental matrix
    """
    # TODO: Your code here
    # Normalize points
    p1_normalized, T1 = normalise2DPts(p1)
    c, md = _check_norm(p1_normalized)
    print("After normalization p1: centroid =", c, ", mean distance =", md)

    p2_normalized, T2 = normalise2DPts(p2)
    c, md = _check_norm(p2_normalized)
    print("After normalization p2: centroid =", c, ", mean distance =", md)
    
    # Compute fundamental matrix with normalized points
    F_normalized = fundamentalEightPoint(p1_normalized, p2_normalized)
    # Denormalize the fundamental matrix
    F = T2.T @ F_normalized @ T1
    return F
