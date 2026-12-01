import numpy as np
import cv2 
import matplotlib.pyplot as plt

#MSE optimization via minimization

def mean_square_error(fixed, moving):
    mse = np.mean((fixed-moving)**2)
    

