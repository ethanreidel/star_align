import numpy as np
import cv2 

# def register(img):

img = cv2.imread("output.jpg", cv2.IMREAD_GRAYSCALE)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
opening = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
#fft = np.fft.fftshift(np.fft.fft2(img))

cv2.imshow("opening", opening)

#cv2.imshow("fft", fft.real)
cv2.waitKey(0)

    