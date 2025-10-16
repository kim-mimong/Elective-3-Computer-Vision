import cv2
import numpy as np
import matplotlib.pyplot as plt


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


def ideal_highpass_filter(shape, cutoff):
    """
    Create ideal high-pass filter to preserve edges and details.

    Parameters:
    - shape: Shape of the filter
    - cutoff: Cutoff frequency

    Returns:
    - Binary mask for high-pass filtering
    """
    return 1 - ideal_lowpass_filter(shape, cutoff)


def gaussian_highpass_filter(shape, cutoff):
    """
    Create Gaussian high-pass filter for smooth high-frequency emphasis.

    Parameters:
    - shape: Shape of the filter
    - cutoff: Cutoff frequency

    Returns:
    - Gaussian mask for high-pass filtering
    """
    return 1 - gaussian_lowpass_filter(shape, cutoff)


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


# Example: High-pass filtering for edge enhancement
img = cv2.imread('image2sm.jpg', 0)
f_shift, magnitude_spectrum = apply_fft(img)

# Create high-pass filters
ideal_hp = ideal_highpass_filter(img.shape, 30)
gaussian_hp = gaussian_highpass_filter(img.shape, 30)

# Apply filters
filtered_ideal_hp = f_shift * ideal_hp
filtered_gaussian_hp = f_shift * gaussian_hp

# Reconstruct images
recon_ideal_hp = inverse_fft(filtered_ideal_hp)
recon_gaussian_hp = inverse_fft(filtered_gaussian_hp)

plt.figure(figsize=(15, 10))
plt.subplot(2, 3, 1)
plt.imshow(img, cmap='gray')
plt.title('Original Image')

plt.subplot(2, 3, 2)
plt.imshow(ideal_hp, cmap='gray')
plt.title('Ideal High-pass Filter')

plt.subplot(2, 3, 3)
plt.imshow(recon_ideal_hp, cmap='gray')
plt.title('Ideal High-pass Result')

plt.subplot(2, 3, 4)
plt.imshow(img, cmap='gray')
plt.title('Original Image')

plt.subplot(2, 3, 5)
plt.imshow(gaussian_hp, cmap='gray')
plt.title('Gaussian High-pass Filter')

plt.subplot(2, 3, 6)
plt.imshow(recon_gaussian_hp, cmap='gray')
plt.title('Gaussian High-pass Result')
plt.show()
