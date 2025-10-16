import cv2
import numpy as np
import matplotlib.pyplot as plt


def gaussian_filter(image, kernel_size=5, sigma=1.0):
    """
    Apply Gaussian filtering for smooth blurring that preserves edges better
    than mean filtering.

    Parameters:
    - image: Input image
    - kernel_size: Size of Gaussian kernel (odd number)
    - sigma: Standard deviation controlling the spread of Gaussian

    Returns:
    - Gaussian blurred image
    """
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)


# Example with different sigma values
img = cv2.imread('image2sm.jpg', 0)
gaussian_blur_small = gaussian_filter(img, 5, 0.5)  # Small sigma - less blur
gaussian_blur_large = gaussian_filter(img, 5, 2.0)  # Large sigma - more blur

# Visual comparison
plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
plt.imshow(img, cmap='gray')
plt.title('Original Image')

plt.subplot(1, 3, 2)
plt.imshow(gaussian_blur_small, cmap='gray')
plt.title('Gaussian Filter (σ=0.5)')

plt.subplot(1, 3, 3)
plt.imshow(gaussian_blur_large, cmap='gray')
plt.title('Gaussian Filter (σ=2.0)')
plt.show()
