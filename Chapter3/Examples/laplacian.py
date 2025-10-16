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


def laplacian_filter(image):
    """
    Apply Laplacian operator for edge detection using second derivatives.

    Parameters:
    - image: Input grayscale image

    Returns:
    - Laplacian of the image highlighting regions of rapid intensity change
    """
    return cv2.Laplacian(image, cv2.CV_64F)


# Example comparing Sobel and Laplacian
img = cv2.imread('imagesm.jpg', 0)

sobel_edges = sobel_filter(img, 'both')
laplacian_edges = laplacian_filter(img)

# Convert to absolute values and uint8 for display
sobel_display = cv2.convertScaleAbs(sobel_edges)
laplacian_display = cv2.convertScaleAbs(laplacian_edges)

plt.figure(figsize=(12, 5))
plt.subplot(1, 3, 1)
plt.imshow(img, cmap='gray')
plt.title('Original Image')

plt.subplot(1, 3, 2)
plt.imshow(sobel_display, cmap='gray')
plt.title('Sobel Edges (1st Derivative)')

plt.subplot(1, 3, 3)
plt.imshow(laplacian_display, cmap='gray')
plt.title('Laplacian Edges (2nd Derivative)')
plt.show()
