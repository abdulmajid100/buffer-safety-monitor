import numpy as np
import math

# Camera specifications
image_width_px = 1920
image_height_px = 1080
horizontal_fov_degrees = 100  # From datasheet
vertical_fov_degrees = 60     # From datasheet (or calculate)

# Convert FOV to radians
h_fov_rad = math.radians(horizontal_fov_degrees)
v_fov_rad = math.radians(vertical_fov_degrees)

# Calculate focal length in pixels from FOV
fx = image_width_px / (2 * math.tan(h_fov_rad / 2))
fy = image_height_px / (2 * math.tan(v_fov_rad / 2))

# Principal point
cx = image_width_px / 2.0
cy = image_height_px / 2.0

# Camera matrix
camera_matrix = np.array([
    [fx,  0,  cx],
    [0,  fy,  cy],
    [0,   0,   1]
], dtype=np.float32)

# Minimal distortion for wide-angle lens
dist_coeffs = np.array([-0.01, 0.01, 0.0, 0.0, 0.0], dtype=np.float32)

print(f"Calculated from FOV:")
print(f"fx = {fx:.2f}")
print(f"fy = {fy:.2f}")
print(f"\nCamera Matrix:\n{camera_matrix}")

np.savez('manual_calibration.npz',
         Camera_matrix=camera_matrix,
         distCoeff=dist_coeffs)
