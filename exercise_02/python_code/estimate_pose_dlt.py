import numpy as np

def estimatePoseDLT(p, P, K):
    # Estimates the pose of a camera using a set of 2D-3D correspondences
    # and a given camera matrix.
    # 
    # p  [n x 2] array containing the undistorted coordinates of the 2D points
    # P  [n x 3] array containing the 3D point positions
    # K  [3 x 3] camera matrix
    #
    # Returns a [3 x 4] projection matrix of the form 
    #           M_tilde = [R_tilde | alpha * t] 
    # where R is a rotation matrix. M_tilde encodes the transformation 
    # that maps points from the world frame to the camera frame

    # Convert 2D to normalized coordinates
    # TODO: Your code here
    inv_K = np.linalg.inv(K)
    p_tilde = (inv_K @ np.hstack([p, np.ones((p.shape[0], 1))]).T).T # ((3 x 3) @ (3 x n)).T = (n x 3)

    # Build measurement matrix Q
    # TODO: Your code here
    P_T = np.hstack([P, np.ones((P.shape[0], 1))]) # (n x 4)
    x = p_tilde[:, 0] # (n x 1)
    y = p_tilde[:, 1]
    xP_T = -1 * x.reshape(-1, 1) * P_T # broadcast multiplication --> (n x 1) * (n x 4) = (n x 4)
    yP_T = -1 * y.reshape(-1, 1) * P_T
    Q = np.ones((P.shape[0]*2, 12))
    Q_x = np.hstack([P_T, np.zeros((P.shape[0], 4)), xP_T])
    Q_y = np.hstack([np.zeros((P.shape[0], 4)), P_T, yP_T])
    Q[::2] = Q_x
    Q[1::2] = Q_y


    # Solve for Q.M_tilde = 0 subject to the constraint ||M_tilde||=1
    # TODO: Your code here
    _, _, Vt = np.linalg.svd(Q)
    M_tilde = Vt[-1].reshape(3, 4) 
    
    # Extract [R | t] with the correct scale
    # TODO: Your code here
    R = M_tilde[:, :3]
    t = M_tilde[:, 3]
    if np.linalg.det(R) < 0:
        R = -1 * R
        t = -1 * t

    # Find the closest orthogonal matrix to R
    # https://en.wikipedia.org/wiki/Orthogonal_Procrustes_problem
    # TODO: Your code here
    U, _, Vt = np.linalg.svd(R)
    R_tilde = U @ Vt

    # Normalization scheme using the Frobenius norm:
    # recover the unknown scale using the fact that R_tilde is a true rotation matrix
    # TODO: Your code here
    scale = np.linalg.norm(R_tilde, 'fro') / np.linalg.norm(R, 'fro')
    t_tilde = scale * t

    # Build M_tilde with the corrected rotation and scale
    # TODO: Your code here
    return np.hstack([R_tilde, t_tilde.reshape(3, 1)])
