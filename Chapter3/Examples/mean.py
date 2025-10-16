import cv2
import numpy as np
import matplotlib.pyplot as plt


def mean_filter(image, kernel_size=3):
    """
    Apply mean filtering to reduce noise by averaging pixel values
    in a local neighborhood.

    Parameters:
    - image: Input grayscale image
    - kernel_size: Size of the averaging window (odd number)

    Returns:
    - Filtered image with reduced noise
    """
    # Create a kernel filled with 1's and normalize by total elements
    kernel = np.ones((kernel_size, kernel_size)) / (kernel_size ** 2)

    # Apply 2D convolution with the kernel
    return cv2.filter2D(image, -1, kernel)


# Example usage with detailed explanation
img = cv2.imread('imagesm.jpg', 0)  # Read as grayscale (0 flag)
filtered_img = mean_filter(img, 5)  # Apply 5x5 mean filter

# Display results
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.imshow(img, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(filtered_img, cmap='gray')
plt.title('After 5x5 Mean Filter')
plt.axis('off')
plt.show()
