import numpy as np
import cv2
import matplotlib.image as mpimg
from matplotlib import pyplot as plt

# ---

def mean_filter(img_gray, w, h):
    '''Applies mean smoothening filter on the image'''
    return cv2.blur(img_gray, (w, h))  # mean filter 3x3

def gaussian_filter(img_gray, w, h, sigma):
    '''Get kernel of Gaussian filter'''
    assert h % 2 == 1 and w % 2 == 1, "kernel size must be odd!"
    return cv2.GaussianBlur(img_gray, (w, h), sigma, sigma)

def sobel_filter(img_gray, ksize=3):
    '''Applies Sobel filter; returns x-gradient, y-gradient and gradient magnitude'''
    assert ksize in (1, 3, 5, 7), "Sobel ksize must be 1, 3, 5 or 7!"
    sobel_x = cv2.Sobel(img_gray, cv2.CV_32F, 1, 0, ksize=ksize)
    sobel_y = cv2.Sobel(img_gray, cv2.CV_32F, 0, 1, ksize=ksize)
    sobel_combined = cv2.magnitude(sobel_x, sobel_y)
    return sobel_x, sobel_y, sobel_combined