#!/usr/bin/env python3
"""
Compatibility script for running Buffer Safety Monitor MLOps system.
This maintains backward compatibility with the existing main.py structure.
"""

import sys
import os
from pathlib import Path

# Add src directory to path for imports
current_dir = Path(__file__).parent
src_dir = current_dir / "src"
sys.path.insert(0, str(src_dir))

try:
    from buffer_safety_monitor.main import main
    
    if __name__ == "__main__":
        main()
        
except ImportError as e:
    print(f"❌ Failed to import MLOps version: {e}")
    print("📋 Falling back to legacy version...")
    
    # Import legacy modules
    import cv2
    from ultralytics import solutions
    
    # Legacy main execution
    def run_legacy():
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
        video_writer = cv2.VideoWriter("parking management.avi", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        
        # Initialize parking management object
        parkingmanager = solutions.ParkingManagement(
            model="yolo11n.pt",  # path to model file
            json_file="bounding_boxes.json",  # path to parking annotations file
        )
        
        try:
            while cap.isOpened():
                ret, im0 = cap.read()
                if not ret:
                    break
                
                results = parkingmanager(im0)
                video_writer.write(results.plot_im)  # write the processed frame.
                
        finally:
            cap.release()
            video_writer.release()
            cv2.destroyAllWindows()  # destroy all opened windows
    
    if __name__ == "__main__":
        run_legacy()