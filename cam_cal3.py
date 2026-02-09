import cv2
import numpy as np

# Load calibration
data = np.load('camera_calibration.npz')
camera_matrix = data['camera_matrix']
dist_coeffs = data['dist_coeffs']

# Connect to camera
rtsp_url = "rtsp://admin:Modoya2025@192.168.0.130:554/Streaming/Channels/101"
cap = cv2.VideoCapture(rtsp_url)

# Get frame size and compute maps ONCE (not in loop!)
ret, frame = cap.read()
h, w = frame.shape[:2]

new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
    camera_matrix, dist_coeffs, (w, h), 1, (w, h)
)

# Pre-compute undistortion maps (HUGE performance boost)
map1, map2 = cv2.initUndistortRectifyMap(
    camera_matrix, dist_coeffs, None, new_camera_matrix, (w, h), cv2.CV_16SC2
)

x, y, w_roi, h_roi = roi

print("Streaming... Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Fast undistortion using pre-computed maps
    undistorted = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)
    undistorted_cropped = undistorted[y:y + h_roi, x:x + w_roi]

    # Resize original frame to match calibrated frame dimensions for side-by-side
    frame_resized = cv2.resize(frame, (w_roi, h_roi))

    # Add labels to frames
    cv2.putText(frame_resized, 'Original', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(undistorted_cropped, 'Calibrated', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Combine frames horizontally (side by side)
    combined = np.hstack((frame_resized, undistorted_cropped))

    # Display combined view
    cv2.imshow('Original vs Calibrated', combined)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
