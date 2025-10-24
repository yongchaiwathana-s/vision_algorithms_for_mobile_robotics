import cv2
import numpy as np

def computeBlurredImages(image_pyramid, num_scales, sift_sigma):
    # The number of octaves can be inferred from the length of the image pyramid

    # TODO: Your code here
    num_index = num_scales + 3
    s_list = [i-1 for i in range(num_index)]
    guassian_std = [2**(sift_sigma*s/num_scales) for s in s_list]
    filter_size = int(np.ceil(max(guassian_std)*3))
    if filter_size % 2 == 0:
        filter_size+=1

    to_return = [] 
    for img in image_pyramid:
        blurred_volume = np.array([cv2.GaussianBlur(img, (filter_size, filter_size), sigmaX=std) for std in guassian_std])
        to_return.append(blurred_volume)

    return to_return # each instance is of different volume (depends on octave)
        
