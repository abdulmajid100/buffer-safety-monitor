#%%
import cv2
import time
from ultralytics import solutions

# RTSP stream details
ip_address = "192.168.0.130"
username = "admin"
password = "Modoya2025"
rtsp_url = f"rtsp://{username}:{password}@{ip_address}:554/Streaming/channels/101"

# Video capture (using FFmpeg backend)
cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
assert cap.isOpened(), "Error reading video stream"

# Get video properties
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
fps = 30 if fps == 0 else fps  # Use default FPS if unavailable
print(f"Width: {w}, Height: {h}, FPS: {fps}")

# Video writer
video_writer = cv2.VideoWriter("parking_management.mp4", cv2.VideoWriter_fourcc(*"H264"), fps, (w, h))

# Initialize parking management
parkingmanager = solutions.ParkingManagement(
    model="yolo11n.pt",
    json_file="bounding_boxes.json",
)

# Time tracking
start_time = time.time()
duration = 30  # Duration in seconds

while cap.isOpened():
    ret, im0 = cap.read()
    if not ret or im0 is None:
        print("Frame not received, skipping...")
        continue

    # Process frame
    results = parkingmanager(im0)

    # Show and save results
    cv2.imshow("Processed Frame", results.plot_im)
    video_writer.write(results.plot_im)

    # Exit after duration
    if time.time() - start_time > duration:
        break
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
video_writer.release()
cv2.destroyAllWindows()
