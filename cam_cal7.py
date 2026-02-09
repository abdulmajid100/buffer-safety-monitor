import cv2
import numpy as np

# Load manual calibration
data = np.load('manual_calibration.npz')
camera_matrix = data['Camera_matrix']
dist_coeffs = data['distCoeff']

print("Loaded Manual Calibration:")
print(f"Camera Matrix:\n{camera_matrix}")
print(f"Distortion:\n{dist_coeffs}")

# Connect to camera
rtsp_url = "rtsp://admin:Modoya2025@192.168.0.130:554/Streaming/Channels/101"
cap = cv2.VideoCapture(rtsp_url)

ret, frame = cap.read()
h, w = frame.shape[:2]

# Get optimal camera matrix
new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
    camera_matrix, dist_coeffs, (w, h), 1, (w, h)
)

# Pre-compute maps
map1, map2 = cv2.initUndistortRectifyMap(
    camera_matrix, dist_coeffs, None, new_camera_matrix, (w, h), cv2.CV_16SC2
)

x, y, w_roi, h_roi = roi

# Create windows
cv2.namedWindow('Original vs Calibrated', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Original vs Calibrated', 1600, 450)

print("\nStreaming with manual calibration...")
print("Press 'q' to quit, '+'/'-' to adjust distortion")

# Distortion adjustment
k1_adjust = 0.0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Apply calibration
    undistorted = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)
    undistorted_cropped = undistorted[y:y + h_roi, x:x + w_roi]

    # Resize and combine
    frame_resized = cv2.resize(frame, (w_roi, h_roi))
    combined = np.hstack((frame_resized, undistorted_cropped))

    # Labels
    cv2.putText(combined, 'Original', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(combined, 'Manual Calibration', (w_roi + 10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow('Original vs Calibrated', combined)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
