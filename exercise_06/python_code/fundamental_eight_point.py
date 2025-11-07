import numpy as np

def fundamentalEightPoint(p1, p2):
    """ The 8-point algorithm for the estimation of the fundamental matrix F

     The eight-point algorithm for the fundamental matrix with a posteriori
     enforcement of the singularity constraint (det(F)=0).
     Does not include data normalization.

     Reference: "Multiple View Geometry" (Hartley & Zisserman 2000), Sect. 10.1 page 262.

     Input: point correspondences
      - p1 np.ndarray(3,N): homogeneous coordinates of 2-D points in image 1
      - p2 np.ndarray(3,N): homogeneous coordinates of 2-D points in image 2

     Output:
      - F np.ndarray(3,3) : fundamental matrix
    """
    # TODO: Your code here
    N = p1.shape[1]
    A = np.zeros((N, 9))
    A[:, 0] = p1[0, :] / p1[2, :] * p2[0, :] / p2[2, :] # x2*x1
    A[:, 1] = p1[1, :] / p1[2, :] * p2[0, :] / p2[2, :] # x2*y1
    A[:, 2] = p2[0, :] / p2[2, :]            # x2
    A[:, 3] = p1[0, :] / p1[2, :] * p2[1, :] / p2[2, :] # y2*x1
    A[:, 4] = p1[1, :] / p1[2, :] * p2[1, :] / p2[2, :] # y2*y1
    A[:, 5] = p2[1, :] / p2[2, :]            # y2
    A[:, 6] = p1[0, :] / p1[2, :]            # x1
    A[:, 7] = p1[1, :] / p1[2, :]            # y1
    A[:, 8] = np.ones(N)          # 1
    _, _, Vt = np.linalg.svd(A) # Vt (V transposed) shape = (4,4). this is homogeneous coordinates --> want the last column of V
    # take the last column of V and normalize
    f = Vt[-1]
    F = f.reshape(3, 3)
    # Enforce the singularity constraint det(F) = 0
    Uf, Sf, Vtf = np.linalg.svd(F)
    Sf[2] = 0  # set the smallest singular value to zero
    F_singular = Uf @ np.diag(Sf) @ Vtf
    
    return F_singular
