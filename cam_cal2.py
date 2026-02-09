import cv2
import numpy as np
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
    undistorted = undistorted[y:y + h_roi, x:x + w_roi]

    cv2.imshow('Calibrated Stream', undistorted)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
