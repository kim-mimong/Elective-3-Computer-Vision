import cv2
import numpy as np
import matplotlib.pyplot as plt


def unsharp_mask(image, kernel_size=(5, 5), sigma=1.0, amount=1.0, threshold=0):
    """
    Apply unsharp masking to enhance image sharpness.

    Parameters:
    - image: Input image
    - kernel_size: Gaussian kernel size for blurring
    - sigma: Gaussian standard deviation
    - amount: Strength of sharpening
    - threshold: Minimum intensity change for sharpening

    Returns:
    - Sharpened image
    """
    # Create blurred version
    blurred = cv2.GaussianBlur(image, kernel_size, sigma)

    # Calculate sharpening mask (difference between original and blurred)
    sharp_mask = image.astype(float) - blurred.astype(float)

    # Apply sharpening with specified amount
    sharpened = image.astype(float) + amount * sharp_mask

    # Clip to valid range [0, 255]
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)

    # Optional: Apply threshold to avoid amplifying noise
    if threshold > 0:
        low_contrast_mask = np.absolute(image.astype(
            float) - blurred.astype(float)) < threshold
        sharpened[low_contrast_mask] = image[low_contrast_mask]

    return sharpened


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


def complete_enhancement_pipeline(image_path):
    """
    Complete image enhancement pipeline demonstrating multiple techniques.

    Parameters:
    - image_path: Path to input image

    Returns:
    - sharpened: Final enhanced image
    - edges: Detected edges for analysis
    """
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image from {image_path}")
        return None, None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    print("Starting image enhancement pipeline...")

    # Step 1: Noise reduction (preserve edges)
    print("Step 1: Applying noise reduction...")
    denoised = cv2.fastNlMeansDenoising(gray)

    # Step 2: Contrast enhancement
    print("Step 2: Enhancing contrast...")
    enhanced = clahe_enhancement(denoised, clip_limit=2.0, grid_size=(8, 8))

    # Step 3: Sharpening
    print("Step 3: Applying sharpening...")
    sharpened = unsharp_mask(enhanced, amount=1.2, threshold=5)

    # Step 4: Edge enhancement for analysis
    print("Step 4: Detecting edges...")
    edges = sobel_filter(sharpened, 'both')
    edges = cv2.convertScaleAbs(edges)

    # Display results
    plt.figure(figsize=(15, 10))

    plt.subplot(2, 3, 1)
    plt.imshow(gray, cmap='gray')
    plt.title('Original Grayscale')
    plt.axis('off')

    plt.subplot(2, 3, 2)
    plt.imshow(denoised, cmap='gray')
    plt.title('Step 1: Denoised')
    plt.axis('off')

    plt.subplot(2, 3, 3)
    plt.imshow(enhanced, cmap='gray')
    plt.title('Step 2: Contrast Enhanced')
    plt.axis('off')

    plt.subplot(2, 3, 4)
    plt.imshow(sharpened, cmap='gray')
    plt.title('Step 3: Sharpened')
    plt.axis('off')

    plt.subplot(2, 3, 5)
    plt.imshow(edges, cmap='gray')
    plt.title('Step 4: Edge Detection')
    plt.axis('off')

    # Quality metrics
    plt.subplot(2, 3, 6)
    # Calculate and display some quality metrics
    original_contrast = np.std(gray)
    enhanced_contrast = np.std(sharpened)

    metrics_text = f"Quality Metrics:\n"
    metrics_text += f"Original Contrast: {original_contrast:.2f}\n"
    metrics_text += f"Enhanced Contrast: {enhanced_contrast:.2f}\n"
    metrics_text += f"Improvement: {((enhanced_contrast/original_contrast)-1)*100:.1f}%"

    plt.text(0.1, 0.5, metrics_text, fontsize=12, verticalalignment='center')
    plt.axis('off')
    plt.title('Quality Assessment')

    plt.tight_layout()
    plt.show()

    print("Pipeline completed successfully!")
    return sharpened, edges


# Example usage
enhanced_img, edges = complete_enhancement_pipeline('imagesm.jpg')
