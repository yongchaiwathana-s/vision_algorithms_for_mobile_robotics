import numpy as np


def pose_vector_to_transformation_matrix(pose_vec: np.ndarray) -> np.ndarray:
    """
    Converts a 6x1 pose vector into a 4x4 transformation matrix.

    Args:
        pose_vec: 6x1 vector representing the pose as [wx, wy, wz, tx, ty, tz]

    Returns:
        T: 4x4 transformation matrix
    """
    # omega = pose_vec[:3]
    # t = pose_vec[3:].reshape(3, 1)
    # theta = np.linalg.norm(omega)
    # k = omega/theta
    # kx, ky, kz = k
    # K = np.array([[0, -kz, ky], [kz, 0, -kx], [-ky, kx, 0]])
    # R = np.eye(3,3) + np.sin(theta)*K + (1-np.cos(theta)*(K@K))

    # return np.hstack((R, t)) # (3, 4)

    pose_vec = np.asarray(pose_vec).flatten()
    omega = pose_vec[0:3]
    t = pose_vec[3:6]

    theta = np.linalg.norm(omega)

    k = omega / theta
    kx, ky, kz = k
    K = np.array([[0,   -kz,  ky],
                    [kz,   0,  -kx],
                    [-ky, kx,   0]])
    R = np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)

    T = np.eye(4)
    T[0:3, 0:3] = R
    T[0:3, 3] = t

    return T
    
