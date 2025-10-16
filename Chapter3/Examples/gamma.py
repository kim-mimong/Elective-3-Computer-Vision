import cv2
import numpy as np
import matplotlib.pyplot as plt


def gamma_correction(image, gamma=1.0):
    """
    Apply gamma correction for non-linear brightness adjustment.

    Parameters:
    - image: Input image
    - gamma: Gamma value 
      - gamma < 1: Brighten image
      - gamma = 1: No change
      - gamma > 1: Darken image

    Returns:
    - Gamma corrected image
    """
    # Build lookup table
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255
                     for i in np.arange(0, 256)]).astype("uint8")

    # Apply gamma correction using lookup table
    return cv2.LUT(image, table)


# Example: Gamma correction with different values
img = cv2.imread('imagesm.jpg', 0)

# Apply different gamma values
gamma_dark = gamma_correction(img, 2.2)    # Darken
gamma_normal = gamma_correction(img, 1.0)  # No change
gamma_bright = gamma_correction(img, 0.5)  # Brighten

plt.figure(figsize=(15, 10))
plt.subplot(2, 3, 1)
plt.imshow(img, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(gamma_dark, cmap='gray')
plt.title('Gamma = 2.2 (Darker)')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(gamma_normal, cmap='gray')
plt.title('Gamma = 1.0 (Normal)')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.imshow(gamma_bright, cmap='gray')
plt.title('Gamma = 0.5 (Brighter)')
plt.axis('off')

# Plot gamma curves
gamma_values = [0.5, 1.0, 2.2]
x = np.linspace(0, 1, 100)
plt.subplot(2, 3, 5)
for gamma in gamma_values:
    y = x ** (1/gamma)
    plt.plot(x, y, label=f'γ={gamma}')
plt.xlabel('Input Intensity')
plt.ylabel('Output Intensity')
plt.title('Gamma Correction Curves')
plt.legend()
plt.grid(True)

plt.subplot(2, 3, 6)
# Show intensity profiles
height = img.shape[0] // 2
plt.plot(img[height, :], label='Original')
plt.plot(gamma_dark[height, :], label='γ=2.2')
plt.plot(gamma_bright[height, :], label='γ=0.5')
plt.xlabel('Pixel Position')
plt.ylabel('Intensity')
plt.title('Intensity Profiles')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
