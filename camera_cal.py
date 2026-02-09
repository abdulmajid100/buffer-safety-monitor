import cv2
import numpy as np
import requests
from requests.auth import HTTPDigestAuth

# Camera connection
camera_ip = "192.168.0.130"
username = "admin"
password = "Modoya2025"

def get_camera_image():
    url = f"http://{camera_ip}/ISAPI/Streaming/channels/101/picture"
    response = requests.get(url, auth=HTTPDigestAuth(username, password))
    img_array = np.asarray(bytearray(response.content), dtype=np.uint8)
    return cv2.imdecode(img_array, cv2.IMREAD_COLOR)

# Capture multiple images (move chessboard to different positions)
images = []
for i in range(15):  # Capture 15 images
    input(f"Position chessboard and press Enter for image {i+1}...")
    img = get_camera_image()
    images.append(img)
    cv2.imwrite(f'cal/calibration_{i}.jpg', img)
    print(f"Saved image {i+1}")

# Chessboard dimensions (inner corners)
CHECKERBOARD = (8, 6)  # Adjust to your chessboard size
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# Prepare object points (0,0,0), (1,0,0), (2,0,0) ...
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)

# Arrays to store object points and image points
objpoints = []  # 3D points in real world
imgpoints = []  # 2D points in image plane

for img in images:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Find chessboard corners
    ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)

    if ret:
        objpoints.append(objp)
        corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        imgpoints.append(corners2)

        # Draw and display corners
        cv2.drawChessboardCorners(img, CHECKERBOARD, corners2, ret)
        cv2.imshow('Chessboard', img)
        cv2.waitKey(500)

cv2.destroyAllWindows()

# Calibrate camera
ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, gray.shape[::-1], None, None
)

print("Camera Matrix:\n", camera_matrix)
print("\nDistortion Coefficients:\n", dist_coeffs)

# Save calibration data
np.savez('camera_calibration.npz',
         camera_matrix=camera_matrix,
         dist_coeffs=dist_coeffs)

# Load calibration data
data = np.load('camera_calibration.npz')
camera_matrix = data['camera_matrix']
dist_coeffs = data['dist_coeffs']

# Get new image from camera
img = get_camera_image()
h, w = img.shape[:2]

# Get optimal camera matrix
new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
    camera_matrix, dist_coeffs, (w, h), 1, (w, h)
)

# Undistort image
undistorted = cv2.undistort(img, camera_matrix, dist_coeffs, None, new_camera_matrix)

# Crop the image (optional)
x, y, w, h = roi
undistorted = undistorted[y:y+h, x:x+w]

# Display results
cv2.imshow('Original', img)
cv2.imshow('Undistorted', undistorted)
cv2.waitKey(0)
cv2.destroyAllWindows()
