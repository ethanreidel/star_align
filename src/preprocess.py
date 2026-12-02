import numpy as np
import cv2 
from collections import deque
from otsu import otsu_threshold

def does_anything_overlap(neighborhood, kernel): #dilation
    rows, cols = kernel.shape
    for row in range(rows):
        for col in range(cols):
            if neighborhood[row, col] == 255 and kernel[row, col] != 0:
                return True
    return False

def is_everything_covered(neighborhood, kernel): #erosion
    rows, cols = kernel.shape

    for row in range(rows):
        for col in range(cols):
            #if all correspodning neighborhood pixels are 255, output 255,
            #if any one is 0, output 0,
            #if kernel value is 0, ignore
            if kernel[row, col] != 0 and neighborhood[row, col] != 255:
                return False
    return True

def morphology(img, kernel, morphology_type="erode"):

    """
    binary image conv2d for morphological inspection
    """

    rows, cols = img.shape
    kernel_size = kernel.shape[0]
    start = (kernel_size//2, kernel_size//2)

    output = np.zeros((rows, cols), dtype=np.uint8)

    for row in range(start[0], rows - start[0]):
        for col in range(start[1], cols - start[1]):
            image_intensities = np.zeros(kernel.shape, dtype=np.uint8)
            anchor_row, anchor_col = (row-start[0]), (col-start[1])
            for sub_row in range(row - start[0], row + start[0]+1):
                for sub_col in range(col - start[1], col + start[1]+1):
                    current_intensity = img[sub_row, sub_col]
                    image_intensities[sub_row-anchor_row, sub_col-anchor_col] = current_intensity
            if morphology_type == "erode": #is everything covered
                if is_everything_covered(image_intensities,kernel) == True:
                    output[row, col] = 255
                else:
                    output[row, col] = 0
            elif morphology_type == "dilate": #does anything overlap
                if does_anything_overlap(image_intensities, kernel) == True:
                    output[row, col] = 255
                else:
                    output[row, col] = 0
            else:
                raise ValueError(f"no morphology type {morphology_type}")
    return output

def morphology_fast(img, kernel, morphology_type="erode"):
    """Binary erosion or dilation using bounded-memory OpenCV operations."""

    rows, cols = img.shape
    kernel_rows, kernel_cols = kernel.shape
    if (kernel_rows != kernel_cols or kernel_rows % 2 == 0 or
            kernel_rows == 0):
        raise ValueError("the structuring element must be a square odd-sized array")
    if morphology_type not in ("erode", "dilate"):
        raise ValueError(f"no morphology type {morphology_type}")

    binary_image = np.asarray(img == 255, dtype=np.uint8)
    binary_kernel = np.asarray(kernel != 0, dtype=np.uint8)
    if not np.any(binary_kernel):
        output = np.zeros((rows, cols), dtype=np.uint8)
        if morphology_type == "erode":
            start = kernel_rows // 2
            output[start:rows - start, start:cols - start] = 255
        return output

    operation = cv2.erode if morphology_type == "erode" else cv2.dilate
    morphed = operation(
        binary_image,
        binary_kernel,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    output = np.zeros((rows, cols), dtype=np.uint8)
    start = kernel_rows // 2
    output[start:rows - start, start:cols - start] = (
        morphed[start:rows - start, start:cols - start] * 255
    )
    return output


def open(img, kernel):
    erode = morphology_fast(img, kernel, "erode")
    dilate = morphology_fast(erode, kernel, "dilate")
    return dilate

def close(img, kernel):
    dilate = morphology_fast(img, kernel, "dilate")
    erode = morphology_fast(dilate, kernel, "erode")
    return erode

def bfs(img, start_row, start_col, label_img, current_label, connectivity):
    rows, cols = img.shape
    queue = deque([(start_row, start_col)])

    label_img[start_row, start_col] = current_label

    if connectivity == 4:
        neighbors = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    elif connectivity == 8:
        neighbors = [
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (-1, 1),
            (1, -1),
            (-1, -1),
        ]
    else:
        raise ValueError(f"No connectivity number: {connectivity}. Try 4 or 8.")

    while queue:
        r, c = queue.popleft()

        for dr, dc in neighbors:
            nr, nc = r + dr, c + dc

            # Validate boundaries, check if foreground, and check if unvisited
            if (
                0 <= nr < rows
                and 0 <= nc < cols
                and img[nr, nc] == 255
                and label_img[nr, nc] == 0
            ):
                label_img[nr, nc] = current_label
                queue.append((nr, nc))

    return label_img


def connected_components(img, connectivity=4):
    rows, cols = img.shape
    label_img = np.zeros((rows, cols), dtype=np.int32)
    current_label = 0

    for row in range(rows):
        for col in range(cols):
            # If foreground and not yet visited
            if img[row, col] == 255 and label_img[row, col] == 0:
                current_label += 1
                label_img = bfs(
                    img, row, col, label_img, current_label, connectivity
                )

    if current_label > 0:
        visual_img = np.zeros_like(img, dtype=np.uint8)
        foreground = label_img > 0
        visual_img[foreground] = (
            label_img[foreground].astype(np.float32) * 255 / current_label
        ).astype(np.uint8)
    else:
        visual_img = np.zeros_like(img, dtype=np.uint8)


    return label_img, current_label


def preprocess(img):
    otsu_img = otsu_threshold(img).astype(np.uint8)


    kernel = np.array([[0, 0, 1, 1, 1, 0, 0],
                   [0, 1, 1, 1, 1, 1, 0],
                   [1, 1, 1, 1, 1, 1, 1],
                   [1, 1, 1, 1, 1, 1, 1],
                   [1, 1, 1, 1, 1, 1, 1],
                   [0, 1, 1, 1, 1, 1, 0],
                   [0, 0, 1, 1, 1, 0, 0]], np.uint8)

    #opening = cv2.morphologyEx(otsu_img, cv2.MORPH_OPEN, kernel)
    opening = open(otsu_img, kernel)
    dilate = morphology_fast(opening, kernel, "dilate")

    labels, count = connected_components(dilate)

    return opening, dilate, labels, count


# img = cv2.imread("output.jpg", cv2.IMREAD_GRAYSCALE) #might be wise to erode/figure out a way to remove tiny stars

# plt.imshow(img)
# plt.show()

# kernel = np.array([[0, 0, 1, 1, 1, 0, 0],
#                    [0, 1, 1, 1, 1, 1, 0],
#                    [1, 1, 1, 1, 1, 1, 1],
#                    [1, 1, 1, 1, 1, 1, 1],
#                    [1, 1, 1, 1, 1, 1, 1],
#                    [0, 1, 1, 1, 1, 1, 0],
#                    [0, 0, 1, 1, 1, 0, 0]], np.uint8)



# # Apply erosion
# opening = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
# dilate = cv2.dilate(opening, kernel)

# plt.imshow(dilate)
# plt.show()

# connected_components(dilate)

# plt.imshow(dilate, cmap="gray")
# plt.show()
# num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(dilate, connectivity=8)

# labels_binary = np.where(labels > 1, 255, 0)

#  #centroid locatiosn pixel x, y pair
#  #what to do after finding centroids? group them.

# #otsu for threshodling -> connected components for finding locations of blobs -> now we need to create some structure within it

# #structure via (min, min), (min, max), (max, min), (max, max) of centroids
# np.set_printoptions(suppress=True)
# rounded = np.round(centroids, decimals=2)
# sorted_indices_rows = np.argsort(rounded[:, 0])
# sorted_indices_cols = np.argsort(rounded[:, 1])
# sorted_rows = rounded[sorted_indices_rows]
# sorted_cols = rounded[sorted_indices_cols]

# r1, r2 = sorted_rows[0], sorted_rows[-1]
# c1, c2 = sorted_cols[0], sorted_cols[-1]
# print(r1, r2, c1, c2)

# cv2.circle(labels_binary, r1[::-1], radius = 50, color=(255, 0, 0))
# cv2.circle(labels_binary, r2[::-1], radius = 50, color=(255, 0, 0))
# cv2.circle(labels_binary, c1[::-1], radius = 50, color=(255, 0, 0))
# cv2.circle(labels_binary, c2[::-1], radius = 50, color=(255, 0, 0))







# plt.imshow(labels_binary, cmap="gray")
# plt.show()


# plt.imshow(output)
# plt.show()

# plt.imshow(img, cmap="gray")
# for i in range(1, num_labels):
#     cx, cy = centroids[i]
#     plt.text(cx, cy, str(i), color='blue', ha='center', va='center', fontsize=1)
# plt.axis("off")
# plt.show()
