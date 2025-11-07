import numpy as np

from linear_triangulation import linearTriangulation

def disambiguateRelativePose(Rots,u3,points0_h,points1_h,K1,K2):
    """ DISAMBIGUATERELATIVEPOSE- finds the correct relative camera pose (among
     four possible configurations) by returning the one that yields points
     lying in front of the image plane (with positive depth).

     Arguments:
       Rots -  3x3x2: the two possible rotations returned by decomposeEssentialMatrix
       u3   -  a 3x1 vector with the translation information returned by decomposeEssentialMatrix
       p1   -  3xN homogeneous coordinates of point correspondences in image 1
       p2   -  3xN homogeneous coordinates of point correspondences in image 2
       K1   -  3x3 calibration matrix for camera 1
       K2   -  3x3 calibration matrix for camera 2

     Returns:
       R -  3x3 the correct rotation matrix
       T -  3x1 the correct translation vector

       where [R|t] = T_C2_C1 = T_C2_W is a transformation that maps points
       from the world coordinate system (identical to the coordinate system of camera 1)
       to camera 2.
    """
    # TODO: Your code here
    M1 = K1 @ np.hstack((np.eye(3), np.zeros((3, 1))))
    # 4 candidate configurations to test [(R1,  u3), (R1, -u3), (R2,  u3), (R2, -u3)]
    R1 = Rots[:, :, 0]
    R2 = Rots[:, :, 1]
    scores = []
    candidates = [(R1,  u3), (R1, -u3), (R2,  u3), (R2, -u3)]
    for R, T in candidates:
        M2 = K2 @ np.hstack((R, T))                 # 3x4
        P = linearTriangulation(points0_h, points1_h, M1, M2)     # 4xN (w≈1)

        # depths in cam1 and cam2
        z1 = P[2, :]
        X2 = R @ P[:3, :] + T                       # 3xN
        z2 = X2[2, :]

        scores.append(np.count_nonzero((z1 > 0) & (z2 > 0)))

    # Select the configuration with the maximum number of positive depths
    R, T = candidates[int(np.argmax(scores))]
    return R, T
