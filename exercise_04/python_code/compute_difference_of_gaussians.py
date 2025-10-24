import cv2
import numpy as np

def computeDifferenceOfGaussians(blurred_images):
    # The number of octaves can be inferred from the length of blurred_images
    # TODO: Your code here
    num_octaves = len(blurred_images)
    to_return = []
    for o in range(num_octaves):
        imgs = blurred_images[o]
        to_return.append(np.array([imgs[i+1] - imgs[i] for i in range(len(imgs)-1)]))
    return to_return


