import numpy as np
import cv2

# ============================================
# ENTER YOUR CAMERA SPECIFICATIONS HERE
# ============================================

# Image resolution (check your RTSP stream)
image_width_px = 1920
image_height_px = 1080

# Sensor specifications (from datasheet)
sensor_width_mm = 5.58      # 1/2.8" sensor
sensor_height_mm = 3.13

# Lens focal length (from datasheet)
focal_length_mm = 2.8       # Check your camera model!

# Distortion (start with zero, adjust if needed)
k1 = -0.1    # Radial distortion
k2 = 0.02
p1 = 0.0    # Tangential distortion
p2 = 0.0
k3 = 0.0

# ============================================
# CALCULATE CAMERA MATRIX
# ============================================

# Calculate focal length in pixels
fx = (focal_length_mm * image_width_px) / sensor_width_mm
fy = (focal_length_mm * image_height_px) / sensor_height_mm

# Principal point (usually image center)
cx = image_width_px / 2.0
cy = image_height_px / 2.0

# Create camera matrix
camera_matrix = np.array([
    [fx,  0,  cx],
    [0,  fy,  cy],
    [0,   0,   1]
], dtype=np.float32)

# Create distortion coefficients
dist_coeffs = np.array([k1, k2, p1, p2, k3], dtype=np.float32)

print("Manual Camera Calibration")
print("=" * 50)
print(f"\nImage Resolution: {image_width_px} × {image_height_px}")
print(f"Sensor Size: {sensor_width_mm} × {sensor_height_mm} mm")
print(f"Focal Length: {focal_length_mm} mm")
print(f"\nCalculated Parameters:")
print(f"fx = {fx:.2f} pixels")
print(f"fy = {fy:.2f} pixels")
print(f"cx = {cx:.2f} pixels")
print(f"cy = {cy:.2f} pixels")
print(f"\nCamera Matrix:\n{camera_matrix}")
print(f"\nDistortion Coefficients:\n{dist_coeffs}")

# Save calibration
np.savez(
    'manual_calibration.npz',
    Camera_matrix=camera_matrix,
    distCoeff=dist_coeffs
)

print("\n✓ Manual calibration saved to 'manual_calibration.npz'")
