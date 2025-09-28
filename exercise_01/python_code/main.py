 #%%
import cv2
import matplotlib.pyplot as plt
import numpy as np
import time

from pose_vector_to_transformation_matrix import \
    pose_vector_to_transformation_matrix
from project_points import project_points
from undistort_image import undistort_image
from undistort_image_vectorized import undistort_image_vectorized


def main():

    # load camera poses

    # each row i of matrix 'poses' contains the transformations that transforms
    # points expressed in the world frame to
    # points expressed in the camera frame

    # TODO: Your code here
    poses = np.loadtxt('../data/poses.txt')
    print('------ poses ------')
    print(poses)
    print(poses.shape)

    # define 3D corner positions
    # [Nx3] matrix containing the corners of the checkerboard as 3D points
    # (X,Y,Z), expressed in the world coordinate system
    # TODO: Your code here
    xw = np.arange(9) * 0.04
    yw = np.arange(6) * 0.04
    zw = np.array([0])

    Xw, Yw, Zw = np.meshgrid(xw, yw, zw)
    world_corners_pos = np.vstack((Xw.ravel(), Yw.ravel(), Zw.ravel(), np.array([1]*Xw.ravel().shape[0]))) # (4, 54)


    # load camera intrinsics
    # TODO: Your code here
    K = np.loadtxt('../data/K.txt')
    print('------ k ------')
    print(K)
    print(K.shape)
    D = np.loadtxt('../data/D.txt')
    print('------ d ------')
    print(D)
    print(D.shape)
    # D = np.array([0,0])

    # load one image with a given index
    # TODO: Your code here
    img_index = 0
    # img = cv2.imread(f'./data/images_undistorted/img_{(img_index+1):04d}.jpg', cv2.IMREAD_GRAYSCALE)
    img = cv2.imread(f'../data/images/img_{(img_index+1):04d}.jpg', cv2.IMREAD_GRAYSCALE)
    print('------ image ------')
    print(img.shape)

    # project the corners on the image
    # compute the 4x4 homogeneous transformation matrix that maps points
    # from the world to the camera coordinate frame

    # TODO: Your code here
    transform_matrix = pose_vector_to_transformation_matrix(poses[img_index])


    # transform 3d points from world to current camera pose
    # TODO: Your code here
    camera_pos = transform_matrix @ world_corners_pos # (4, 4) x (4, 54) = (4, 54)

    # undistort image with bilinear interpolation
    """ Remove this comment if you have completed the code until here """
    # start_t = time.time()
    # img_undistorted = undistort_image(img, K, D, bilinear_interpolation=True)
    # print('Undistortion with bilinear interpolation completed in {}'.format(
    #     time.time() - start_t))

    # vectorized undistortion without bilinear interpolation
    # start_t = time.time()
    # img_undistorted_vectorized = undistort_image_vectorized(img, K, D)
    # print('Vectorized undistortion completed in {}'.format(
    #     time.time() - start_t))
    
    # plt.clf()
    # plt.close()
    # fig, axs = plt.subplots(2)
    # axs[0].imshow(img, cmap='gray')
    # axs[0].set_axis_off()
    # axs[0].set_title('With undistortion')
    # axs[1].imshow(img_undistorted_vectorized, cmap='gray')
    # axs[1].set_axis_off()
    # axs[1].set_title('Without bilinear interpolation')
    # plt.show()
    

    # calculate the cube points to then draw the image
    # TODO: Your code here
    cube_pts_base = project_points(camera_pos[:3, :], K, np.array([0,0])).reshape(-1, 6, 9) # (2, 54)

    world_corners_pos_top = world_corners_pos
    world_corners_pos_top[2, :] = world_corners_pos[2, :] - 0.04
    camera_pos_top = transform_matrix @ world_corners_pos_top
    cube_pts_top = project_points(camera_pos_top[:3, :], K, np.array([0,0])).reshape(-1, 6, 9) # (2, 54)
    
    # Plot the cube
    """ Remove this comment if you have completed the code until here """
    plt.clf()
    plt.close()
    img_undistorted_vectorized = undistort_image_vectorized(img, K, D)
    plt.imshow(img_undistorted_vectorized, cmap='gray')

    lw = 3
    # plt.plot(cube_pts_base[0, :],
    #          cube_pts_base[1, :],
    #          'r.',
    #          linewidth=lw)
    
    # plt.plot(cube_pts_top[0, :],
    #          cube_pts_top[1, :],
    #          'b.',
    #          linewidth=lw)
    cube_index = [(1, 3), (1, 5), (3, 5), (3, 3), (1, 3)]
    rows, cols = zip(*cube_index)
    test = cube_pts_base[0, rows, cols]
    
    # base layer of the cube
    plt.plot(cube_pts_base[0, rows, cols],
             cube_pts_base[1, rows, cols],
             'r-',
             linewidth=lw)

    # # top layer of the cube
    plt.plot(cube_pts_top[0, rows, cols],
             cube_pts_top[1, rows, cols],
             'b-',
             linewidth=lw)
    
    stacked_points = np.vstack((cube_pts_base[:, rows[:-1], cols[:-1]], cube_pts_top[:, rows[:-1], cols[:-1]])).T # (N, 4)

    # # vertical lines
    for i in range(len(stacked_points)):
        plt.plot(stacked_points[i][[0, 2]], stacked_points[i][[1, 3]], 'g-', linewidth=lw)

    # plt.plot(cube_pts[[2, 3], 0], cube_pts[[2, 3], 1], 'r-', linewidth=lw)
    # plt.plot(cube_pts[[4, 5], 0], cube_pts[[4, 5], 1], 'r-', linewidth=lw)
    # plt.plot(cube_pts[[6, 7], 0], cube_pts[[6, 7], 1], 'r-', linewidth=lw)

    plt.show()

    # to test distortion
    # und_img = undistort_image_vectorized(image2, K, D)

    # # Show results
    # plt.figure(figsize=(10,5))
    # plt.subplot(1,2,1)
    # plt.title("Original Image")
    # plt.imshow(image2, cmap='gray')
    # plt.axis('off')
    # plt.subplot(1,2,2)
    # plt.title("Undistorted Image")
    # plt.imshow(und_img, cmap='gray')
    # plt.axis('off')
    # plt.show()


if __name__ == "__main__":
    main()
