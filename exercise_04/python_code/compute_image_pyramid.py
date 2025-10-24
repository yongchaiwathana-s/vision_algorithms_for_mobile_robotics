import cv2

def computeImagePyramid(img, num_octaves):
    """just downsampled (by 1/2x) images based on num_octaves"""
    to_return = [img]
    downsampled = img

    for i in range(num_octaves-1):
        downsampled = cv2.resize(downsampled, None, fx=0.5, fy=0.5)
        to_return.append(downsampled)

    return to_return

