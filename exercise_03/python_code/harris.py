import numpy as np
from scipy import signal


def harris(img, patch_size, kappa):
    """ Returns the harris scores for an image given a patch size and a kappa value
        The returned scores are of the same shape as the input image """

    # TODO: Your code here
    # Compute image gradients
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
    # Compute the response of the detector at each pixel
    det_M = (S_x2 * S_y2) - (S_xy ** 2)
    trace_M = S_x2 + S_y2
    harris_scores = det_M - kappa * (trace_M ** 2)  

    return np.where(harris_scores < 0, 0, harris_scores) 
    

