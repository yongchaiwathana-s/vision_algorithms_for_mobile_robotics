import numpy as np

from fundamental_eight_point_normalized import fundamentalEightPointNormalized

def estimateEssentialMatrix(p1, p2, K1, K2):
    """ estimates the essential matrix given matching point coordinates,
        and the camera calibration K

     Input: point correspondences
      - p1 np.ndarray(3,N): homogeneous coordinates of 2-D points in image 1
      - p2 np.ndarray(3,N): homogeneous coordinates of 2-D points in image 2
      - K1 np.ndarray(3,3): calibration matrix of camera 1
      - K2 np.ndarray(3,3): calibration matrix of camera 2

     Output:
      - E np.ndarray(3,3) : fundamental matrix
    """
    # TODO: Your code here
    F = fundamentalEightPointNormalized(p1, p2)
    E = K2.T @ F @ K1
    U, S, Vt = np.linalg.svd(E)

    # 3) Enforce essential constraints: rank-2, s1 == s2, s3 = 0
    # Fix improper rotations from numerical SVD
    if np.linalg.det(U) < 0:   U[:, -1] *= -1
    if np.linalg.det(Vt) < 0:  Vt[-1, :] *= -1

    s = 0.5 * (S[0] + S[1])    # make the first two singular values equal
    E = U @ np.diag([s, s, 0.0]) @ Vt

    return E
