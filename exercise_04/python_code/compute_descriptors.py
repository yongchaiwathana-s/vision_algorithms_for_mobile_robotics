import cv2
import numpy as np

def getGaussianKernel(size, sigma):
    return cv2.getGaussianKernel(size, sigma)


def getImageGradient(image):

    # TODO: Your code here
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)

    # same shape as image -- pixel-wise magnitude and orientation of gradient
    magnitude = np.hypot(gx, gy)
    orientation = (np.degrees(np.arctan2(gy, gx)) + 360) % 360  # map to [0,360)
    return magnitude, orientation


def derotatePatch(img, loc, patch_size, orientation):
    # Extract a derotated patch centered at loc (y,x).
    # it can't be worse than a 45 degree rotation, so lets pad 
    # under this assumption. Then it will be enough for sure.
    # TODO: Your code here
    y0, x0 = loc
    half = patch_size // 2
    pad = int(np.ceil(np.sqrt(2) * half))  # pad enough to allow rotation
    padded = np.pad(img, pad, mode='reflect')

    # adjust center after padding
    y0 += pad
    x0 += pad

    # rotation matrix for angle (from degrees)
    theta = np.radians(orientation)
    cos_t, sin_t = np.cos(theta), np.sin(theta)

    patch = np.zeros((patch_size, patch_size), dtype=np.float32)
    
    # compute derotated patch  
    for px in range(patch_size):
        for py in range(patch_size):
            dx = px - half
            dy = py - half

            # rotate by -orientation
            rx = cos_t * dx + sin_t * dy
            ry = -sin_t * dx + cos_t * dy

            # map back to image coordinates
            yy = int(round(y0 + ry))
            xx = int(round(x0 + rx))

            if 0 <= yy < padded.shape[0] and 0 <= xx < padded.shape[1]:
                patch[py, px] = padded[yy, xx]
            else:
                patch[py, px] = 0.0  # out of bounds fallback

    return patch
            
    # TODO: Your code here

            # rotate patch by angle ori
    # TODO: Your code here

            # move coordinates to patch
    # TODO: Your code here

            # sample image (using nearest neighbor sampling as opposed to more
            # accuracte bilinear sampling)
    # TODO: Your code here
    # Return the patch
    # TODO: Your code here


def computeDescriptors(blurred_images, keypoint_locations, rotation_invariant=False):
    """
    Compute simplified 128D SIFT descriptors for given keypoints.

    blurred_images: list or np.array of blurred images (shape: (O, S, H, W))
    keypoint_locations: list of (o, s, y, x)
    rotation_invariant: bool, if True, derotate patches before computing histograms
    """
    
    # TODO: Your code here
    patch_size = 16
    num_bins = 8
    cell_size = 4
    sigma_window = 1.5 * 16

    descriptors = []

    for kp in keypoint_locations:
        o, s, y, x = kp 

        # get corresponding img for the keypoints in a specific scale
        # ex. if it's scale 2, you want the 3rd pic in the octave (s=1), when s starts from -1 to (num_scale+1)
        img = blurred_images[o][s]
        H, W = img.shape
        if not (0 <= y < H and 0 <= x < W):
            continue
        
        # optionally derotate patch
        if rotation_invariant:
            pass
            # patch = derotatePatch(img, (y, x), patch_size, ori)

        # simple 16x16 centered crop
        half = patch_size // 2
        y0, x0 = int(y), int(x) # center of patch
        top = max(0, y0 - half)
        left = max(0, x0 - half)
        bottom = min(H, y0 + half)
        right = min(W, x0 + half)
        patch = np.zeros((patch_size, patch_size), dtype=np.float32)
        patch[:bottom-top, :right-left] = img[top:bottom, left:right]

        # compute gradients of the (possibly rotated) patch
        # shape = 16 x 16
        magnitude, orientation = getImageGradient(patch)

        # weight magnitudes by spatial Gaussian
        # to get a blob (and not really a square patch anymore)
        gwin = getGaussianKernel(patch_size, sigma_window)
        magnitude *= gwin

        # divide into 4x4 cells, build 8-bin orientation histograms
        # ret
        desc = []
        for cy in range(4):
            for cx in range(4):
                patch_y0 = cy * cell_size
                patch_x0 = cx * cell_size
                sub_mag = magnitude[patch_y0:patch_y0 + cell_size, patch_x0:patch_x0 + cell_size].ravel()
                sub_ang = orientation[patch_y0:patch_y0 + cell_size, patch_x0:patch_x0 + cell_size].ravel()

                # Return: array of values of the histogram, bin_edges (length(hist)+1)
                hist, _ = np.histogram(sub_ang, bins=np.linspace(0, 360, num_bins+1),
                                       weights=sub_mag)
                desc.extend(hist)

        desc = np.array(desc, dtype=np.float32) # shape: (128,)
        # normalize descriptor
        norm = np.linalg.norm(desc)
        if norm < 1e-8:
            continue
        desc /= norm
        descriptors.append(desc)

    return np.vstack(descriptors)







