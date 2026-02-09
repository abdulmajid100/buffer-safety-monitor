import cv2
import numpy as np
import glob

# Chessboard dimensions
Ch_Dim = (8, 6)  # corners (vertical, horizontal)
Sq_size = 24  # millimeters
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# Generate 3D object points
obj3 = np.zeros((Ch_Dim[0] * Ch_Dim[1], 3), np.float32)
index = 0
for i in range(Ch_Dim[0]):
    for j in range(Ch_Dim[1]):
        obj3[index][0] = i * Sq_size
        obj3[index][1] = j * Sq_size
        index += 1

# Storage arrays
obj_points_3D = []  # 3D points in real world space
img_points_2D = []  # 2D points in image plane

# Load calibration images
image_files = glob.glob("cal/*.jpg")
print(f"Found {len(image_files)} calibration images")

# Process each image
for idx, image_path in enumerate(image_files):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Find chessboard corners
    ret, corners = cv2.findChessboardCorners(gray, Ch_Dim, None)

    if ret == True:
        obj_points_3D.append(obj3)
        corners2 = cv2.cornerSubPix(gray, corners, (3, 3), (-1, -1), criteria)
        img_points_2D.append(corners2)

        # Draw and display (optional)
        img_with_corners = cv2.drawChessboardCorners(img.copy(), Ch_Dim, corners2, ret)
        cv2.imshow('Chessboard Detection', img_with_corners)
        cv2.waitKey(200)

        print(f"✓ Image {idx + 1}/{len(image_files)}: Chessboard found")
    else:
        print(f"✗ Image {idx + 1}/{len(image_files)}: Chessboard NOT found")

cv2.destroyAllWindows()

# Check if we have enough images
if len(obj_points_3D) < 10:
    print(f"⚠ Warning: Only {len(obj_points_3D)} valid images. Recommended: 10-20")

if len(obj_points_3D) == 0:
    print("❌ No valid calibration images found!")
    exit()

# Perform calibration
print("\nCalibrating camera...")
ret, mtx, dist_coeff, R_vecs, T_vecs = cv2.calibrateCamera(
    obj_points_3D, img_points_2D, gray.shape[::-1], None, None
)

# Calculate reprojection error
mean_error = 0
for i in range(len(obj_points_3D)):
    img_points2, _ = cv2.projectPoints(obj_points_3D[i], R_vecs[i], T_vecs[i], mtx, dist_coeff)
    error = cv2.norm(img_points_2D[i], img_points2, cv2.NORM_L2) / len(img_points2)
    mean_error += error

mean_error = mean_error / len(obj_points_3D)

print("✓ Calibration complete!")
print(f"\nCamera Matrix:\n{mtx}")
print(f"\nDistortion Coefficients:\n{dist_coeff}")
print(f"\nReprojection Error: {mean_error:.4f} pixels")

if mean_error < 0.5:
    print("✓ Excellent calibration!")
elif mean_error < 1.0:
    print("✓ Good calibration")
else:
    print("⚠ Calibration quality could be improved - try more images")

# Save calibration data
np.savez(
    "CalibrationMatrix_college_cpt.npz",
    Camera_matrix=mtx,
    distCoeff=dist_coeff,
    RotationalV=R_vecs,
    TranslationV=T_vecs,
)

print("\n✓ Calibration data saved to 'CalibrationMatrix_college_cpt.npz'")
