import numpy as np

def normalise2DPts(pts):
    """  normalises 2D homogeneous points

     Function translates and normalises a set of 2D homogeneous points
     so that their centroid is at the origin and their mean distance from
     the origin is sqrt(2).

     Usage:   [pts_tilde, T] = normalise2dpts(pts)

     Argument:
       pts -  3xN array of 2D homogeneous coordinates

     Returns:
       pts_tilde -  3xN array of transformed 2D homogeneous coordinates.
       T         -  The 3x3 transformation matrix, pts_tilde = T*pts
    """
    # TODO: Your code here
    # points given in homogeneous coordinates
    new_pts = pts[:2, :] / pts[2, :]
    centroid = np.mean(new_pts, axis=1)
    # vector from centroid to each point
    pts_centered = new_pts - centroid[:, np.newaxis]
    scale = np.sqrt(2) / np.mean(np.linalg.norm(pts_centered, axis=0))
    T = np.array([[scale, 0, -scale * centroid[0]],
                  [0, scale, -scale * centroid[1]],
                  [0, 0, 1]])
    pts_tilde = T @ pts
    return pts_tilde, T
