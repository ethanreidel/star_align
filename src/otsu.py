import numpy as np
import cv2
import matplotlib.pyplot as plt
from decorator import debug_numpy

def create_histogram(img):
    histogram = np.zeros(256)
    rows, cols = img.shape
    for row in range(rows):
        for col in range(cols):
            intensity = img[row, col]
            histogram[intensity] +=1
    return histogram / (img.shape[0] * img.shape[1])

def calculate_CDF(normalized_histogram):
    CDF_histogram = np.zeros(normalized_histogram.shape)
    current_frequency = 0
    for i, intensity in enumerate(normalized_histogram):
        if i == normalized_histogram.shape:
            break
        current_frequency += intensity
        CDF_histogram[i] = current_frequency
    return CDF_histogram

def calculate_weighted_mean(cdf, range_tuple, cumulative_probability):
    total_intensity = 0
    for i in range(range_tuple[0], range_tuple[1]):
        total_intensity += (i * cdf[i])
    mu = total_intensity / cumulative_probability
    return mu

def otsu_threshold(img):
    """
    perform otsu thresholding for binarization
    
    """
    normalized_histogram = create_histogram(img)
    max_intensity = img.max()
    best_variance = 0
    best_threshold = 0

    for candidate_threshold in range(1, max_intensity):
        #for each intensity value, we want to look at C0={0..t-1} and C1 = {t...L-1}
        #so for intensity = 1, C0={0}, C1={1..255}
        class_0 = normalized_histogram[0:candidate_threshold]
        class_1 = normalized_histogram[candidate_threshold:max_intensity]

        range_0 = (0, candidate_threshold)
        range_1 = (candidate_threshold, max_intensity)

        CDF_0 = calculate_CDF(class_0) #left half CDF, w0
        CDF_1 = calculate_CDF(class_1) #right half CDF, w1

        mu_0 = calculate_weighted_mean(normalized_histogram, range_0, CDF_0[-1])
        mu_1 = calculate_weighted_mean(normalized_histogram, range_1, CDF_1[-1])

        variance = CDF_0[-1] * CDF_1[-1] * ((mu_0 - mu_1) ** 2)

        if variance >= best_variance:
            best_threshold = candidate_threshold
            best_variance = variance
    thresholded = np.where(img > best_threshold, 255, 0)
    return thresholded

def main():
    img = cv2.imread("/home/ethanreidel/DIP_Final_Project/data/09_open_cluster_M37_png/Light0001.png", cv2.IMREAD_GRAYSCALE).astype(np.uint8)

    img_blurred = cv2.GaussianBlur(img, (5, 5), 0)

    ret, otsu_cv2 = cv2.threshold(img_blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)


    cv2.imwrite("cv2otsu.jpg", otsu_cv2)

    #optimal threshold
    thresholded = otsu_threshold(img_blurred)

    rows, cols = img.shape

    

    cv2.imwrite("difference.png", np.abs(otsu_cv2-output))
    
    return output





if __name__ == "__main__":
    main()