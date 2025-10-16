import cv2
import numpy as np
import matplotlib.pyplot as plt


def median_filter(image, kernel_size=3):
    """
    Apply median filtering - excellent for salt-and-pepper noise removal
    while preserving edges.

    Parameters:
    - image: Input image
    - kernel_size: Size of the window (odd number)

    Returns:
    - Image with reduced impulse noise
    """
    return cv2.medianBlur(image, kernel_size)

# Example with noisy image


def add_salt_pepper_noise(image, salt_prob=0.01, pepper_prob=0.01):
    """Add salt and pepper noise to image for demonstration"""
    noisy = np.copy(image)
    # Salt noise (white pixels)
    salt_mask = np.random.random(image.shape) < salt_prob
    noisy[salt_mask] = 255
    # Pepper noise (black pixels)
    pepper_mask = np.random.random(image.shape) < pepper_prob
    noisy[pepper_mask] = 0
    return noisy


# Create and clean noisy image
img = cv2.imread('imagesm.jpg', 0)
noisy_img = add_salt_pepper_noise(img)
cleaned_img = median_filter(noisy_img, 3)

plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
plt.imshow(img, cmap='gray')
plt.title('Original Image')

plt.subplot(1, 3, 2)
plt.imshow(noisy_img, cmap='gray')
plt.title('With Salt & Pepper Noise')

plt.subplot(1, 3, 3)
plt.imshow(cleaned_img, cmap='gray')
plt.title('After Median Filtering')
plt.show()
