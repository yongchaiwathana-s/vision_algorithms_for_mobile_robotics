import numpy as np


def decomposeEssentialMatrix(E):
    """ Given an essential matrix, compute the camera motion, i.e.,  R and T such
     that E ~ T_x R
     
     Input:
       - E(3,3) : Essential matrix

     Output:
       - R(3,3,2) : the two possible rotations
       - u3(3,1)   : a vector with the translation information
    """
    # TODO: Your code here
    W = np.array([[0, -1, 0],
                  [1, 0, 0],
                  [0, 0, 1]])
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:  U[:, -1] *= -1
    if np.linalg.det(Vt) < 0: Vt[-1, :] *= -1
    u3 = U[:, 2]

    R1 = U @ W  @ Vt
    R2 = U @ W.T @ Vt
    # Fix improper rotations if needed
    if np.linalg.det(R1) < 0: R1 *= -1
    if np.linalg.det(R2) < 0: R2 *= -1

    # candidates = [(R1,  u3), (R1, -u3), (R2,  u3), (R2, -u3)]


    # U, S, Vt = np.linalg.svd(E)
    # W = np.array([[0, -1, 0],
    #               [1, 0, 0],
    #               [0, 0, 1]])
    # u3 = U[:, 2]
    # R1 = U @ W @ Vt # shape (3,3)
    # R2 = U @ W.T @ Vt # shape (3,3)
    # # Ensure proper rotations with det(R) = +1
    # if np.linalg.det(R1) < 0:
    #     R1 = -R1
    # if np.linalg.det(R2) < 0:
    #     R2 = -R2

    return np.stack((R1, R2), axis=-1), u3.reshape(3,1)  # Rots shape (3,3,2), u3 shape (3,1)
