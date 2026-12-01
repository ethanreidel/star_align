import numpy as np
import cv2 
import matplotlib.pyplot as plt
# def register(img):

# img = cv2.imread("output.jpg", cv2.IMREAD_GRAYSCALE)
# kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
# opening = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
# #fft = np.fft.fftshift(np.fft.fft2(img))

# cv2.imshow("opening", opening)

# #cv2.imshow("fft", fft.real)
# cv2.waitKey(0)


img = cv2.imread("output.jpg", cv2.IMREAD_GRAYSCALE) #might be wise to erode/figure out a way to remove tiny stars

#kernel = np.ones((5, 5), np.uint8)
kernel = np.array([[0, 0, 1, 1, 1, 0, 0],
                   [0, 1, 1, 1, 1, 1, 0],
                   [1, 1, 1, 1, 1, 1, 1],
                   [1, 1, 1, 1, 1, 1, 1],
                   [1, 1, 1, 1, 1, 1, 1],
                   [0, 1, 1, 1, 1, 1, 0],
                   [0, 0, 1, 1, 1, 0, 0]], np.uint8)
# Apply erosion
opening = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
dilate = cv2.dilate(opening, kernel)
plt.imshow(dilate, cmap="gray")
plt.show()
num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(dilate, connectivity=8)

labels_binary = np.where(labels > 1, 255, 0)

 #centroid locatiosn pixel x, y pair
 #what to do after finding centroids? group them.

#otsu for threshodling -> connected components for finding locations of blobs -> now we need to create some structure within it

#structure via (min, min), (min, max), (max, min), (max, max) of centroids
np.set_printoptions(suppress=True)
rounded = np.round(centroids, decimals=2)
sorted_indices_rows = np.argsort(rounded[:, 0])
sorted_indices_cols = np.argsort(rounded[:, 1])
sorted_rows = rounded[sorted_indices_rows]
sorted_cols = rounded[sorted_indices_cols]

r1, r2 = sorted_rows[0], sorted_rows[-1]
c1, c2 = sorted_cols[0], sorted_cols[-1]
print(r1, r2, c1, c2)

cv2.circle(labels_binary, r1[::-1], radius = 50, color=(255, 0, 0))
cv2.circle(labels_binary, r2[::-1], radius = 50, color=(255, 0, 0))
cv2.circle(labels_binary, c1[::-1], radius = 50, color=(255, 0, 0))
cv2.circle(labels_binary, c2[::-1], radius = 50, color=(255, 0, 0))







plt.imshow(labels_binary, cmap="gray")
plt.show()


# plt.imshow(output)
# plt.show()

# plt.imshow(img, cmap="gray")
# for i in range(1, num_labels):
#     cx, cy = centroids[i]
#     plt.text(cx, cy, str(i), color='blue', ha='center', va='center', fontsize=1)
# plt.axis("off")
# plt.show()