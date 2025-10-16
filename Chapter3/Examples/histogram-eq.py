import cv2
import numpy as np
import matplotlib.pyplot as plt


def histogram_equalization(image):
    """
    Apply global histogram equalization to improve image contrast.

    Parameters:
    - image: Input grayscale image

    Returns:
    - Contrast enhanced image
    """
    # For grayscale images
    return cv2.equalizeHist(image)


def clahe_enhancement(image, clip_limit=2.0, grid_size=(8, 8)):
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)
    for better local contrast enhancement.

    Parameters:
    - image: Input grayscale image
    - clip_limit: Threshold for contrast limiting
    - grid_size: Size of grid for local processing

    Returns:
    - Locally contrast enhanced image
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    return clahe.apply(image)


# Example: Compare different contrast enhancement methods
img = cv2.imread('image4sm.jpg', 0)  # Use a low-contrast image

# Apply enhancement techniques
equalized = histogram_equalization(img)
clahe_enhanced = clahe_enhancement(img, 2.0, (8, 8))

# Plot histograms and images
plt.figure(figsize=(15, 10))

# Original image and histogram
plt.subplot(3, 2, 1)
plt.imshow(img, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(3, 2, 2)
plt.hist(img.ravel(), 256, [0, 256])
plt.title('Original Histogram')

# Global histogram equalization
plt.subplot(3, 2, 3)
plt.imshow(equalized, cmap='gray')
plt.title('Global Histogram Equalization')
plt.axis('off')

plt.subplot(3, 2, 4)
plt.hist(equalized.ravel(), 256, [0, 256])
plt.title('Equalized Histogram')

# CLAHE
plt.subplot(3, 2, 5)
plt.imshow(clahe_enhanced, cmap='gray')
plt.title('CLAHE Enhanced')
plt.axis('off')

plt.subplot(3, 2, 6)
plt.hist(clahe_enhanced.ravel(), 256, [0, 256])
plt.title('CLAHE Histogram')

plt.tight_layout()
plt.show()
