import cv2
import time

# Replace with your RTSP URL (including username, password, IP, port, path)
rtsp_url = "rtsp://admin:Modoya2025@192.168.0.130:554/Streaming/Channels/101"

# Open the RTSP stream
cap = cv2.VideoCapture(rtsp_url)

if not cap.isOpened():
    print("Error: Cannot open RTSP stream")
    exit()

frame_interval = 5  # seconds between snapshots
last_capture_time = 0
snapshot_folder = "test2q/"

import os
os.makedirs(snapshot_folder, exist_ok=True)

print("Starting to capture images from RTSP stream...")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    current_time = time.time()
    if current_time - last_capture_time >= frame_interval:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(snapshot_folder, f"snapshot_{timestamp}.jpg")
        cv2.imwrite(filename, frame)
        print(f"Saved snapshot: {filename}")
        last_capture_time = current_time

    # Optional: show live video (press 'q' to quit)
    cv2.imshow("RTSP Stream", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
