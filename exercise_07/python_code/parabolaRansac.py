import numpy as np


def parabolaRansac(data, max_noise):
    """
    best_guess_history is 3xnum_iterations with the polynome coefficients
    from polyfit of the BEST GUESS SO FAR at each iteration columnwise and
    max_num_inliers_history is 1xnum_iterations, with the inlier count of the
    BEST GUESS SO FAR at each iteration.
    """

    # TODO: Your code here
    best_guess_history = []
    max_num_inliers_history = []
    for i in range(100):    
        # randomly sample 3 points
        sample_indices = np.random.choice(data.shape[1], 3, replace=False)
        sample_points = data[:, sample_indices]
        # fit parabola (y = ax^2 + bx + c) to these points
        # polyfit returns [a, b, c]
        guess = np.polyfit(sample_points[0, :], sample_points[1, :], 2)
        # polyval returns the y values for given x values and coefficients
        residuals = np.abs(data[1, :] - np.polyval(guess, data[0, :]))
        inliers = residuals < max_noise
        num_inliers = np.sum(inliers)

        # update best guess if current guess has more inliers
        if i == 0 or num_inliers > max_num_inliers_history[-1]:
            best_guess_history.append(guess)
            max_num_inliers_history.append(num_inliers)
        # keep previous best guess otherwise (keep best after each iteration)
        else:
            best_guess_history.append(best_guess_history[-1])
            max_num_inliers_history.append(max_num_inliers_history[-1])
    return np.array(best_guess_history).T, np.array(max_num_inliers_history)