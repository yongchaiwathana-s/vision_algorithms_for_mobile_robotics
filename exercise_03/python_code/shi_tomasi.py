import numpy as np
from scipy import signal


def shi_tomasi(img, patch_size):
    """ Returns the shi-tomasi scores for an image and patch size patch_size
        The returned scores are of the same shape as the input image """

    
    # TODO: Your code here
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel_y = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]])
    I_x = signal.convolve2d(img, sobel_x, mode='valid') # (H-2, W-2)
    I_y = signal.convolve2d(img, sobel_y, mode='valid') # (H-2, W-2)
    I_x2 = I_x ** 2
    I_y2 = I_y ** 2     
    I_xy = I_x * I_y
    # Compute products of derivatives at every pixel
    # Compute sums of the products of derivatives at each pixel
    kernel = np.ones((patch_size, patch_size))
    S_x2 = signal.convolve2d(I_x2, kernel, mode='valid') # (H-1-patch_size, W-1-patch_size)
    S_y2 = signal.convolve2d(I_y2, kernel, mode='valid') # (H-1-patch_size, W-1-patch_size)
    S_xy = signal.convolve2d(I_xy, kernel, mode='valid') # (H-1-patch_size, W-1-patch_size)

    # Define M = [[a1, a2], [a3, a4]] = [[S_x2, S_xy], [S_xy, S_y2]]
    # then the eigenvalues of M are given by:
    # eig1, eig2 = (tr +/- sqrt(tr^2 - 4*det)) / 2
    # where tr = a1 + a4 and det = a1*a4 - a2*a3
    # discriminant: Δ = (a1 − a4)**2 + 4 * a2 * a3 and eig1, eig2 = (tr +/- sqrt(Δ)) / 2
    a1 = S_x2
    a2 = S_xy
    a3 = S_xy
    a4 = S_y2

    # Compute the response of the detector at each pixel
    tr = a1 + a4              
    diff = a1 - a4
    # discriminant (always >= 0 for real eigenvalues if matrices are real)
    disc = diff*diff + 4.0*a2*a3

    # numeric safety: clamp small negatives to zero
    disc = np.maximum(disc, 0.0)
    s = np.sqrt(disc)

    # this is not necessary that eig1 >= eig2
    eig1 = (tr + s) * 0.5
    eig2 = (tr - s) * 0.5

    return np.minimum(eig1, eig2)
    

