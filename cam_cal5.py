import cv2
import numpy as np

# Load calibration
data = np.load('CalibrationMatrix_college_cpt.npz')
camera_matrix = data['Camera_matrix']
dist_coeffs = data['distCoeff']

# Connect to camera
rtsp_url = "rtsp://admin:Modoya2025@192.168.0.130:554/Streaming/Channels/101"
cap = cv2.VideoCapture(rtsp_url)

# Get frame size
ret, frame = cap.read()
h, w = frame.shape[:2]

new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
    camera_matrix, dist_coeffs, (w, h), 1, (w, h)
)

# Pre-compute undistortion maps
map1, map2 = cv2.initUndistortRectifyMap(
    camera_matrix, dist_coeffs, None, new_camera_matrix, (w, h), cv2.CV_16SC2
)

x, y, w_roi, h_roi = roi

# Create named windows with NORMAL flag (allows resizing)
cv2.namedWindow('Original Stream', cv2.WINDOW_NORMAL)
cv2.namedWindow('Calibrated Stream', cv2.WINDOW_NORMAL)

# Optional: Set initial window size (not image size!)
cv2.resizeWindow('Original Stream', 960, 540)  # Half of 1920x1080
cv2.resizeWindow('Calibrated Stream', 960, 540)

print("Streaming... Press 'q' to quit, 'f' to toggle fullscreen")

fullscreen_original = False
fullscreen_calibrated = False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Apply calibration (image stays original size)
    undistorted = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)
    undistorted_cropped = undistorted[y:y + h_roi, x:x + w_roi]

    # Add labels
    cv2.putText(frame, 'Original', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(undistorted_cropped, 'Calibrated', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Display (OpenCV handles window scaling, not image)
    cv2.imshow('Original Stream', frame)
    cv2.imshow('Calibrated Stream', undistorted_cropped)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    elif key == ord('f'):
        # Toggle fullscreen for calibrated window
        fullscreen_calibrated = not fullscreen_calibrated
        if fullscreen_calibrated:
            cv2.setWindowProperty('Calibrated Stream', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.setWindowProperty('Calibrated Stream', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)

cap.release()
cv2.destroyAllWindows()
