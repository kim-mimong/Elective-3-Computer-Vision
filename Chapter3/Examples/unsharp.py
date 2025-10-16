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


# Example: Unsharp masking with different parameters
img = cv2.imread('image3sm.jpg', 0)

# Apply different sharpening amounts
sharp_mild = unsharp_mask(img, amount=0.5)
sharp_medium = unsharp_mask(img, amount=1.0)
sharp_strong = unsharp_mask(img, amount=2.0)

# Apply with noise threshold
sharp_denoised = unsharp_mask(img, amount=1.5, threshold=10)

plt.figure(figsize=(15, 10))
plt.subplot(2, 3, 1)
plt.imshow(img, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(sharp_mild, cmap='gray')
plt.title('Unsharp Mask (Amount=0.5)')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(sharp_medium, cmap='gray')
plt.title('Unsharp Mask (Amount=1.0)')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.imshow(sharp_strong, cmap='gray')
plt.title('Unsharp Mask (Amount=2.0)')
plt.axis('off')

plt.subplot(2, 3, 5)
plt.imshow(sharp_denoised, cmap='gray')
plt.title('Unsharp Mask (Amount=1.5, Threshold=10)')
plt.axis('off')

# Compare edge regions
crop_region = img[100:200, 100:200]
crop_sharp = sharp_medium[100:200, 100:200]

plt.subplot(2, 3, 6)
plt.imshow(np.hstack([crop_region, crop_sharp]), cmap='gray')
plt.title('Comparison: Original (Left) vs Sharpened (Right)')
plt.axis('off')

plt.tight_layout()
plt.show()
