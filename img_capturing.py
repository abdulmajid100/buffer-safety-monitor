import cv2

# Replace with your RTSP stream URL
# Replace with your camera's IP address, username, and password
ip_address = "192.168.0.130"
username = "admin"
password = "Modoya2025"

# Construct the RTSP URL
# Replace with your camera's IP address, username, and password
ip_address = "192.168.0.130"
username = "admin"
password = "Modoya2025"

# Construct the RTSP URL
rtsp_url = f"rtsp://{username}:{password}@{ip_address}:554/Streaming/channels/101"

# Start video capture
cap = cv2.VideoCapture(rtsp_url)

if not cap.isOpened():
    print("Error: Could not open RTSP stream.")
else:
    # Read a single frame from the stream
    ret, frame = cap.read()

    if ret:
        # Save the captured frame as an image
        cv2.imwrite("captured_image.jpg", frame)
        print("Image captured successfully!")
    else:
        print("Error: Could not read frame.")

# Release the video capture object
cap.release()
