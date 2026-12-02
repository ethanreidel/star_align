import numpy as np
import cv2 
import matplotlib.pyplot as plt

#MSE optimization via minimization

def conv2d(img, kernel):
    """
    performs convolution (actually cross-correlation) with given kernel    
    """

    rows, cols = img.shape
    k_rows, k_cols = kernel.shape

    if k_rows != k_cols or k_rows % 2 ==0 or k_cols % 2 == 0:
        raise ValueError("invalid kernel shape, only accepts odd shaped kernels at this point")

    start = (k_rows//2, k_cols//2)
    output = np.zeros((rows, cols), dtype=np.float32)

    for row in range(start[0], rows - start[0]):
        for col in range(start[1], cols - start[1]):
            total = 0
            k_row = 0
            for sub_row in range(row - start[0], row + start[0]+1):
                k_col = 0
                for sub_col in range(col - start[1], col + start[1]+1):
                    total += (img[sub_row, sub_col] * kernel[k_row, k_col])
                    k_col+=1
                k_row+=1        
            else:
                output[row, col] = total
    return output

def sobel_gradient(img):
    sobel_x = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]])

    sobel_y = np.array([[-1, -2, -1],
                    [0, 0, 0],
                    [1, 2, 1]])

    img_sobel_vertical_edges = conv2d(img.astype(np.float32), sobel_x)
    img_sobel_horizontal_edges = conv2d(img.astype(np.float32), sobel_y)

    return img_sobel_vertical_edges, img_sobel_horizontal_edges

def fast_sobel(img):
    sobel_x = np.array([[-1, 0, 1],
                        [-2, 0, 2],
                        [-1, 0, 1]])
    
    sobel_y = np.array([[-1, -2, -1],
                    [0, 0, 0],
                    [1, 2, 1]])

    img_sobel_vertical_edges = cv2.filter2D(img.astype(np.float32), -1, sobel_x)
    img_sobel_horizontal_edges = cv2.filter2D(img.astype(np.float32), -1, sobel_y)

    return img_sobel_vertical_edges, img_sobel_horizontal_edges


def rotate_translate(img, homogeneous_matrix):
    return cv2.warpAffine(
        img,
        homogeneous_matrix,
        (img.shape[1], img.shape[0]),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
    )


def gradient_descent_step(fixed, moving, theta, translation_x, translation_y, learning_rate):
    #gradient descent: new params vector = p - lr * grad(L w.r.t. parameters)
    #so shapes: [tx, ty, theta] - scalar * [dtx, dty, dtheta] = [new_tx, new_ty, new_theta]

    if fixed.shape != moving.shape:
        raise ValueError("fixed and moving images must have the same shape")

    fixed = fixed.astype(np.float32, copy=False)
    moving = moving.astype(np.float32, copy=False)

    height, width = moving.shape
    center_x = (width - 1) / 2.0
    center_y = (height - 1) / 2.0
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    rotation_translation_matrix = np.array([
        [cos_theta, -sin_theta, center_x - cos_theta * center_x + sin_theta * center_y + translation_x],
        [sin_theta, cos_theta, center_y - sin_theta * center_x - cos_theta * center_y + translation_y],
    ], dtype=np.float32)

    #grad_x, grad_y = sobel_gradient(moving)

    grad_x, grad_y = fast_sobel(moving)

    moving_warped = rotate_translate(moving, rotation_translation_matrix)
    grad_x_warped = rotate_translate(grad_x, rotation_translation_matrix)
    grad_y_warped = rotate_translate(grad_y, rotation_translation_matrix)

    residual = moving_warped - fixed

    y, x = np.indices(fixed.shape, dtype=np.float32)
    moving_x = cos_theta * (x - center_x) - sin_theta * (y - center_y) + center_x + translation_x
    moving_y = sin_theta * (x - center_x) + cos_theta * (y - center_y) + center_y + translation_y
    valid = (moving_x >= 0) & (moving_x < width) & (moving_y >= 0) & (moving_y < height)
    N = max(int(np.count_nonzero(valid)), 1)

    dI_dtheta = (
        grad_x_warped * (-sin_theta * (x - center_x) - cos_theta * (y - center_y))
        + grad_y_warped * (cos_theta * (x - center_x) - sin_theta * (y - center_y))
    )

    parameters = np.array([translation_x, translation_y, theta])

    gradient = (2 / N) * np.array([
        np.sum(residual[valid] * grad_x_warped[valid]),
        np.sum(residual[valid] * grad_y_warped[valid]),
        np.sum(residual[valid] * dI_dtheta[valid]),
    ])

    new_params = parameters - learning_rate * gradient
    return new_params


def register_pair(
    fixed,
    moving,
    theta=0.0,
    translation_x=0.0,
    translation_y=0.0,
    learning_rate=1e-5,
    iterations=100,
):
    """Run a fixed number of gradient-descent registration steps."""
    parameters = np.array([translation_x, translation_y, theta], dtype=np.float64)

    for _ in range(iterations):
        parameters = gradient_descent_step(
            fixed,
            moving,
            theta=parameters[2],
            translation_x=parameters[0],
            translation_y=parameters[1],
            learning_rate=learning_rate,
        )
        

    return parameters
