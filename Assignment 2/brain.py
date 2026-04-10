import matplotlib.pyplot as plt
import pydicom
import pydicom.data
import numpy as np
import copy
import os

# ==========================================
# 1. LOAD IMAGE AND COMPUTE ORIGINAL K-SPACE
# ==========================================
base = r"C:\Users\0geda\OneDrive - University of Cape Town\Desktop\Fourth Year\HUB4049F\Assignment 2 MRI attached files 29 March 2026 523 AM"
dcm = "brain.dcm"

# Load the DICOM file
filename = pydicom.data.data_manager.get_files(base, dcm)[0]
im = pydicom.dcmread(filename)
image_data = im.pixel_array

# Compute original k-space (shifted so 0Hz is in the center)
ks = np.fft.fftshift(np.fft.fft2(image_data))

# Get image dimensions and center coordinates
rows, cols = ks.shape
crow, ccol = rows // 2, cols // 2

# ==========================================
# HELPER FUNCTION: PLOT K-SPACE + IMAGE
# ==========================================
def plot_results(title, modified_kspace, show_log_kspace=True):
    """
    Plots modified k-space and reconstructed image side-by-side.
    Similar colour scheme to Student C (grayscale with log scaling for k-space).
    Includes axis numbers/labels.
    """
    # Reconstruct the image from the modified k-space
    reconstructed_image = np.abs(np.fft.ifft2(np.fft.ifftshift(modified_kspace)))
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(title, fontsize=16, fontweight='bold')
    
    # ===== LEFT PLOT: Modified K-Space =====
    if show_log_kspace:
        # Use log(1+abs) to show both bright center and faint periphery (Student C style)
        kspace_display = np.log(1 + np.abs(modified_kspace))
        im1 = axes[0].imshow(kspace_display, cmap='gray')
    else:
        im1 = axes[0].imshow(np.abs(modified_kspace), cmap='gray')
    
    axes[0].set_title("Modified K-Space", fontsize=14)
    axes[0].set_xlabel("k_x (Frequency Encoding)")
    axes[0].set_ylabel("k_y (Phase Encoding)")
    
    # Add axis numbers (ticks) for k-space
    axes[0].set_xticks(np.linspace(0, cols, 5))
    axes[0].set_xticklabels([f"{int(x-cols//2)}" for x in np.linspace(0, cols, 5)])
    axes[0].set_yticks(np.linspace(0, rows, 5))
    axes[0].set_yticklabels([f"{int(y-rows//2)}" for y in np.linspace(0, rows, 5)])
    
    # ===== RIGHT PLOT: Reconstructed Image =====
    axes[1].imshow(reconstructed_image, cmap='gray')
    axes[1].set_title("Resulting Image", fontsize=14)
    axes[1].set_xlabel("x (cm)")
    axes[1].set_ylabel("y (cm)")
    
    # Add axis numbers (ticks) for image space (assuming FOV ~ 16 cm)
    fov_cm = 16  # Typical brain FOV in cm
    axes[1].set_xticks(np.linspace(0, cols, 5))
    axes[1].set_xticklabels([f"{((x-cols//2)/cols * fov_cm):.1f}" for x in np.linspace(0, cols, 5)])
    axes[1].set_yticks(np.linspace(0, rows, 5))
    axes[1].set_yticklabels([f"{((y-rows//2)/rows * fov_cm):.1f}" for y in np.linspace(0, rows, 5)])
    
    plt.tight_layout()
    plt.show()

# ==========================================
# DISPLAY ORIGINAL IMAGE AND K-SPACE
# ==========================================
print("=" * 60)
print("QUESTION 3: K-SPACE MANIPULATIONS")
print("=" * 60)
print("\nDisplaying original brain image and its k-space...")
plot_results("Original Brain Image and K-Space", ks, show_log_kspace=True)

# ==========================================
# Q3(a): ZERO OUT THE PERIPHERY (Low-Pass Filter)
# ==========================================
print("\n--- Q3(a): Zeroing out periphery (low-pass filter) ---")
ks_a = copy.deepcopy(ks)

# Create a circular mask (radius matches the "red circle" in the assignment)
radius = 30  # Adjust this value if needed
Y, X = np.ogrid[:rows, :cols]
dist_from_center = np.sqrt((X - ccol)**2 + (Y - crow)**2)
mask = dist_from_center <= radius

# Zero out everything outside the circle (periphery)
ks_a[~mask] = 0

plot_results("3(a) Periphery Zeroed Out (Low-Pass Filter)", ks_a)

# ==========================================
# Q3(b): RF SPIKE AT POSITION A (Near Centre, Horizontal Axis)
# ==========================================
print("\n--- Q3(b): RF spike at position A (near centre, horizontal axis) ---")
ks_b = copy.deepcopy(ks)

# Spike on the horizontal axis (k_x), offset from center
spike_val = np.max(np.abs(ks)) * 500  # Make spike extremely bright
ks_b[crow, ccol - 40] = spike_val   # Position A: left of centre on k_x axis

plot_results("3(b) RF Spike at Position A (Horizontal Axis - Vertical Stripes)", ks_b)

# ==========================================
# Q3(c): RF SPIKE AT POSITION B (Off-Axis, Higher Frequency)
# ==========================================
print("\n--- Q3(c): RF spike at position B (off-axis, higher frequency) ---")
ks_c = copy.deepcopy(ks)

# Spike further away and off-axis (diagonal) -> higher spatial frequency
ks_c[crow - 60, ccol - 70] = spike_val   # Position B: top-left quadrant

plot_results("3(c) RF Spike at Position B (Diagonal & Higher Frequency - Diagonal Stripes)", ks_c)

# ==========================================
# Q3(d): ZERO OUT JUST UNDER HALF OF K-SPACE (Partial Fourier)
# ==========================================
print("\n--- Q3(d): Zeroing out just under half of k-space (Partial Fourier) ---")
ks_d = copy.deepcopy(ks)

# Zero out the bottom half, leaving a small overlap past the centre
# This exploits conjugate symmetry to reconstruct the image
ks_d[crow + 10:, :] = 0   # Keep ~10 lines above centre for overlap

plot_results("3(d) Just Under Half of K-Space Zeroed (Partial Fourier Imaging)", ks_d)

# ==========================================
# Q3(e): WRAP-AROUND / ALIASING ARTEFACT (CORRECTED)
# ==========================================
print("\n--- Q3(e): Wrap-around artifact (undersampling in frequency-encoding direction) ---")
ks_e = copy.deepcopy(ks)

# To replicate the SPECIFIC wrap-around artifact shown in the assignment figure (3.1(c)),
# we need to undersample in the FREQUENCY-ENCODING direction (columns).
# This halves the FOV in the x-direction, causing LEFT and RIGHT sides to wrap into the image.
#
# WRONG approach (top-bottom wrap):
#   ks_e[1::2, :] = 0  # Zeroing rows -> wrap from top/bottom
#
# CORRECT approach (left-right wrap - matches assignment figure):
ks_e[:, 1::2] = 0   # Zero every other column -> wrap from left/right sides

plot_results("3(e) Undersampled K-Space (Wrap-around / Aliasing from Left-Right Sides)", ks_e)

# ==========================================
# BONUS: Show the difference between the two wrap-around types
# ==========================================
print("\n--- BONUS: Comparison of wrap-around directions ---")

# Top-bottom wrap (phase encoding direction)
ks_topbottom = copy.deepcopy(ks)
ks_topbottom[1::2, :] = 0
plot_results("BONUS: Undersampled in Phase Direction (Top-Bottom Wrap)", ks_topbottom)

print("\n" + "=" * 60)
print("COMPLETE: All figures generated successfully!")
print("=" * 60)
print("\nKey Takeaways for Q3(e):")
print("  - Zeroing columns (frequency direction) -> left-right wrap (matches assignment)")
print("  - Zeroing rows (phase direction) -> top-bottom wrap (different artifact)")
print("  - The assignment figure shows anatomy wrapping from the SIDES")
print("  - Therefore, undersampling in frequency-encoding direction is correct")