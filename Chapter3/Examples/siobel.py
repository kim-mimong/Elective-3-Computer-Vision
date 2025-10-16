import cv2
import numpy as np
import matplotlib.pyplot as plt


def sobel_filter(image, direction='both'):
    """
    Apply Sobel operator for edge detection using first derivatives.

    Parameters:
    - image: Input grayscale image
    - direction: 'x' (horizontal), 'y' (vertical), or 'both'

    Returns:
    - Edge magnitude or gradient image
    """
    if direction == 'x':
        # Detect vertical edges
        return cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    elif direction == 'y':
        # Detect horizontal edges
        return cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    else:
        # Combine both directions for full edge detection
        sobel_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        # Compute gradient magnitude
        magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        return magnitude


# Example demonstrating different Sobel directions
img = cv2.imread('imagesm.jpg', 0)

sobel_x = sobel_filter(img, 'x')
sobel_y = sobel_filter(img, 'y')
sobel_combined = sobel_filter(img, 'both')

# Normalize for display
sobel_x_norm = cv2.convertScaleAbs(sobel_x)
sobel_y_norm = cv2.convertScaleAbs(sobel_y)
sobel_combined_norm = cv2.convertScaleAbs(sobel_combined)

plt.figure(figsize=(15, 10))
plt.subplot(2, 2, 1)
plt.imshow(img, cmap='gray')
plt.title('Original Image')

plt.subplot(2, 2, 2)
plt.imshow(sobel_x_norm, cmap='gray')
plt.title('Sobel X (Vertical Edges)')

plt.subplot(2, 2, 3)
plt.imshow(sobel_y_norm, cmap='gray')
plt.title('Sobel Y (Horizontal Edges)')

plt.subplot(2, 2, 4)
plt.imshow(sobel_combined_norm, cmap='gray')
plt.title('Sobel Combined (All Edges)')
plt.show()
