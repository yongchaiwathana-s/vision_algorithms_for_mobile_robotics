import numpy as np

from utils import cross2Matrix

def linearTriangulation(p1, p2, M1, M2):
    """ Linear Triangulation
     Input:
      - p1 np.ndarray(3, N): homogeneous coordinates of points in image 1
      - p2 np.ndarray(3, N): homogeneous coordinates of points in image 2
      - M1 np.ndarray(3, 4): projection matrix corresponding to first image
      - M2 np.ndarray(3, 4): projection matrix corresponding to second image

     Output:
      - P np.ndarray(4, N): homogeneous coordinates of 3-D points
    """
    # TODO: Your code here
    # construct matrix A such that A*P = 0
    N = p1.shape[1]
    P = np.zeros((4, N))
    for i in range(N):
        x1 = p1[:, i] # shape (3,)
        x2 = p2[:, i]
        A1 = cross2Matrix(x1) @ M1 # shape (3,4)
        A2 = cross2Matrix(x2) @ M2 # shape (3,4)
        A = np.vstack((A1, A2)) # shape (6,4)
        # solve for P using SVD
        _, _, Vt = np.linalg.svd(A) # Vt (V transposed) shape = (4,4). this is homogeneous coordinates --> want the last column of V
        V = Vt.T
        # take the last column of V and normalize
        P[:, i] = V[:, -1] / V[-1, -1]  # normalize to make homogeneous coordinate 1
    return P

