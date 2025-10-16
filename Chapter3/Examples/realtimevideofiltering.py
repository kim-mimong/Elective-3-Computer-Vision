import datetime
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


def real_time_filters():
    """
    Demonstrate real-time image filtering using webcam feed.
    Shows multiple filters applied simultaneously.
    """
    cap = cv2.VideoCapture(1)

    if not cap.isOpened():
        print("Error: Could not open webcam")
        return

    print("Starting real-time filtering...")
    print("Press 'q' to quit, 's' to save snapshot")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break

        # Convert to grayscale for processing
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Apply different filters in real-time
        gaussian = gaussian_filter(gray, 7, 2)
        edges = sobel_filter(gray, 'both')
        edges = cv2.convertScaleAbs(edges)

        # Apply bilateral filter for comparison
        bilateral = bilateral_filter(gray, 9, 75, 75)

        # Resize for display
        display_size = (400, 300)
        original_resized = cv2.resize(gray, display_size)
        gaussian_resized = cv2.resize(gaussian, display_size)
        edges_resized = cv2.resize(edges, display_size)
        bilateral_resized = cv2.resize(bilateral, display_size)

        # Create display layout
        top_row = np.hstack([original_resized, gaussian_resized])
        bottom_row = np.hstack([edges_resized, bilateral_resized])
        display_frame = np.vstack([top_row, bottom_row])

        # Add labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(display_frame, 'Original', (10, 30), font, 1, 255, 2)
        cv2.putText(display_frame, 'Gaussian Blur', (410, 30), font, 1, 255, 2)
        cv2.putText(display_frame, 'Edge Detection',
                    (10, 330), font, 1, 255, 2)
        cv2.putText(display_frame, 'Bilateral Filter',
                    (410, 330), font, 1, 255, 2)

        # Display frame
        cv2.imshow('Real-time Image Filters', display_frame)

        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save snapshot
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(f"snapshot_{timestamp}.jpg", display_frame)
            print(f"Snapshot saved: snapshot_{timestamp}.jpg")

    cap.release()
    cv2.destroyAllWindows()
    print("Real-time filtering stopped.")


# Uncomment to run (requires webcam)
real_time_filters()
