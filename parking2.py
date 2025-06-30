#%%
import cv2
import time
from ultralytics import solutions

# Replace with your camera's IP address, username, and password
ip_address = "192.168.0.130"
username = "admin"
password = "Modoya2025"

# Construct the RTSP URL
rtsp_url = f"rtsp://{username}:{password}@{ip_address}:554/Streaming/channels/101"

# Video capture
cap = cv2.VideoCapture(rtsp_url)
assert cap.isOpened(), "Error reading video file"

# Video writer
w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
fps = 30 if fps == 0 else fps  # Default to 30 FPS if not available
video_writer = cv2.VideoWriter("parking_management.avi", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

# Initialize parking management object
parkingmanager = solutions.ParkingManagement(
    model="yolo11n.pt",  # path to model file
    json_file="bounding_boxes.json",  # path to parking annotations file
)

# Start time tracking
start_time = time.time()
duration = 30  # Duration in seconds

# Capture video for the specified duration
while cap.isOpened():
    ret, im0 = cap.read()
    if not ret:
        break

    # Check if 30 seconds have elapsed
    if time.time() - start_time > duration:
        break

    # Process the frame
    results = parkingmanager(im0)

    # Write the processed frame
    video_writer.write(results.plot_im)

# Release resources
cap.release()
video_writer.release()
cv2.destroyAllWindows()  # Destroy all opened windows
