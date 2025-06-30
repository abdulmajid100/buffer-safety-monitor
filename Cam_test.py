import cv2

# Replace with your camera's IP address, username, and password
ip_address = "192.168.0.130"
username = "admin"
password = "Modoya2025"

# Construct the RTSP URL
rtsp_url = f"rtsp://{username}:{password}@{ip_address}:554/Streaming/channels/101"

# Initial display size
display_width = 800
display_height = 600

# Open the video stream
cap = cv2.VideoCapture(rtsp_url)

if not cap.isOpened():
    print("Error: Could not open video stream.")
else:
    while True:
        # Read a frame from the stream
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame.")
            break

        # Resize the frame to fit the screen
        resized_frame = cv2.resize(frame, (display_width, display_height))

        # Add text overlay with instructions
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(resized_frame, f"Size: {display_width}x{display_height}", (10, 30), font, 0.7, (0, 255, 0), 2)
        cv2.putText(resized_frame, "Press + to increase size", (10, 60), font, 0.7, (0, 255, 0), 2)
        cv2.putText(resized_frame, "Press - to decrease size", (10, 90), font, 0.7, (0, 255, 0), 2)
        cv2.putText(resized_frame, "Press r to reset size", (10, 120), font, 0.7, (0, 255, 0), 2)
        cv2.putText(resized_frame, "Press q to quit", (10, 150), font, 0.7, (0, 255, 0), 2)

        # Display the resized frame with instructions
        cv2.imshow('IP Camera Stream (Resizable)', resized_frame)

        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF

        # Break the loop on 'q' key press
        if key == ord('q'):
            break
        # Increase size with '+' key
        elif key == ord('+') or key == ord('='):
            display_width = min(display_width + 100, 1920)
            display_height = min(display_height + 75, 1080)
            print(f"Display size: {display_width}x{display_height}")
        # Decrease size with '-' key
        elif key == ord('-') or key == ord('_'):
            display_width = max(display_width - 100, 320)
            display_height = max(display_height - 75, 240)
            print(f"Display size: {display_width}x{display_height}")
        # Reset size with 'r' key
        elif key == ord('r'):
            display_width = 800
            display_height = 600
            print(f"Display size reset to: {display_width}x{display_height}")

# Release the video capture object and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()
