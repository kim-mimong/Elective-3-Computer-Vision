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


def ideal_lowpass_filter(shape, cutoff):
    """
    Create ideal low-pass filter in frequency domain.

    Parameters:
    - shape: Shape of the filter (same as image)
    - cutoff: Cutoff frequency (radius from center)

    Returns:
    - Binary mask for low-pass filtering
    """
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2  # Center coordinates

    # Create circular mask
    mask = np.zeros((rows, cols), np.uint8)
    mask = cv2.circle(mask, (ccol, crow), cutoff, 1, -1)

    return mask


def gaussian_lowpass_filter(shape, cutoff):
    """
    Create Gaussian low-pass filter for smooth frequency response.

    Parameters:
    - shape: Shape of the filter
    - cutoff: Cutoff frequency controlling spread

    Returns:
    - Gaussian mask for low-pass filtering
    """
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2

    # Create coordinate grids
    x = np.arange(0, cols)
    y = np.arange(0, rows)
    X, Y = np.meshgrid(x, y)

    # Compute distance from center
    dist = np.sqrt((X - ccol)**2 + (Y - crow)**2)

    # Gaussian function
    mask = np.exp(-(dist**2) / (2 * (cutoff**2)))

    return mask


# Example: Compare ideal vs Gaussian low-pass filters
img = cv2.imread('imagesm.jpg', 0)
f_shift, magnitude_spectrum = apply_fft(img)

# Create filters
ideal_lp = ideal_lowpass_filter(img.shape, 30)
gaussian_lp = gaussian_lowpass_filter(img.shape, 30)

# Apply filters
filtered_ideal = f_shift * ideal_lp
filtered_gaussian = f_shift * gaussian_lp

# Reconstruct images
recon_ideal = inverse_fft(filtered_ideal)
recon_gaussian = inverse_fft(filtered_gaussian)

plt.figure(figsize=(15, 10))
plt.subplot(2, 3, 1)
plt.imshow(img, cmap='gray')
plt.title('Original Image')

plt.subplot(2, 3, 2)
plt.imshow(ideal_lp, cmap='gray')
plt.title('Ideal Low-pass Filter')

plt.subplot(2, 3, 3)
plt.imshow(recon_ideal, cmap='gray')
plt.title('Ideal Filtered Image')

plt.subplot(2, 3, 4)
plt.imshow(img, cmap='gray')
plt.title('Original Image')

plt.subplot(2, 3, 5)
plt.imshow(gaussian_lp, cmap='gray')
plt.title('Gaussian Low-pass Filter')

plt.subplot(2, 3, 6)
plt.imshow(recon_gaussian, cmap='gray')
plt.title('Gaussian Filtered Image')
plt.show()
