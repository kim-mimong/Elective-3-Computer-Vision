import cv2
import numpy as np
import matplotlib.pyplot as plt


def apply_fft(image):
    """
    Apply Fast Fourier Transform to analyze image in frequency domain.

    Parameters:
    - image: Input grayscale image

    Returns:
    - f_shift: Shifted FFT result (DC component at center)
    - magnitude_spectrum: Visualizable magnitude spectrum
    """
    # Apply Fourier Transform
    f = np.fft.fft2(image)

    # Shift zero frequency to center
    f_shift = np.fft.fftshift(f)

    # Compute magnitude spectrum for visualization
    # Log scale for better visualization
    magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1)

    return f_shift, magnitude_spectrum


def inverse_fft(f_shift):
    """
    Convert frequency domain back to spatial domain.

    Parameters:
    - f_shift: Shifted FFT result

    Returns:
    - Reconstructed spatial domain image
    """
    # Shift back
    f_ishift = np.fft.ifftshift(f_shift)

    # Inverse FFT
    img_back = np.fft.ifft2(f_ishift)

    # Take real part (imaginary part should be very small)
    return np.abs(img_back)


# Example: Visualize image in frequency domain
img = cv2.imread('image2sm.jpg', 0)

# Apply FFT
f_shift, magnitude_spectrum = apply_fft(img)

# Reconstruct image
reconstructed_img = inverse_fft(f_shift)

plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
plt.imshow(img, cmap='gray')
plt.title('Original Image')

plt.subplot(1, 3, 2)
plt.imshow(magnitude_spectrum, cmap='gray')
plt.title('Magnitude Spectrum')

plt.subplot(1, 3, 3)
plt.imshow(reconstructed_img, cmap='gray')
plt.title('Reconstructed Image')
plt.show()

# Check reconstruction quality
print(f"Reconstruction MSE: {np.mean((img - reconstructed_img)**2)}")
