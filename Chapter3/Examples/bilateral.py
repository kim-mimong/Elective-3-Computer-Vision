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


def bilateral_filter(image, d=9, sigma_color=75, sigma_space=75):
    """
  Apply bilateral filtering - edge-preserving smoothing that considers
  both spatial distance and intensity difference.

  Parameters:
  - image: Input image
  - d: Diameter of pixel neighborhood
  - sigma_color: Filter sigma in color space
  - sigma_space: Filter sigma in coordinate space

  Returns:
  - Edge-preserving smoothed image
  """
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)


# Example comparing different filters
img = cv2.imread('imagesm.jpg', 0)
gaussian = gaussian_filter(img, 9, 2)
bilateral = bilateral_filter(img, 9, 75, 75)

plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
plt.imshow(img, cmap='gray')
plt.title('Original Image')

plt.subplot(1, 3, 2)
plt.imshow(gaussian, cmap='gray')
plt.title('Gaussian Filter - Blurs Edges')

plt.subplot(1, 3, 3)
plt.imshow(bilateral, cmap='gray')
plt.title('Bilateral Filter - Preserves Edges')
plt.show()
