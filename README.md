# Industrial Buffer Detection & Safety Monitoring System

Real-time buffer region monitoring with human detection using YOLO11 for industrial safety and empty/occupied detection in manufacturing environments.

## Overview

Adapted YOLO detection system for dual-purpose industrial monitoring: buffer zone status detection and human safety monitoring. Processes IP camera feeds to detect buffer occupancy while ensuring worker safety through human detection [[4]].

## Files

- `main.py` - Main monitoring script with dual detection
- `bounding_boxes.json` - Buffer region and safety zone annotations

## Key Features

- Real-time buffer region monitoring (empty/occupied)
- Human detection for safety compliance
- YOLO11 multi-object detection
- Safety alerts for human presence in restricted zones
- Video output with dual annotations
- RTSP camera integration

## Technology Stack

- **Detection**: Ultralytics YOLO11 for objects and humans
- **Vision**: OpenCV
- **Camera**: RTSP protocol
- **Output**: MP4 video with safety annotations

## System Architecture

- **IP Camera**: RTSP stream processing
- **YOLO Model**: yolo11n.pt for industrial objects and human detection
- **Monitoring Zones**: JSON-defined buffer areas and safety zones
- **Output**: Annotated video with buffer status and safety alerts

## Industrial Applications

- **Manufacturing**: Production line buffer monitoring
- **Safety**: Human detection in restricted areas
- **Automation**: Real-time status for control systems
- **Compliance**: Visual safety verification and documentation

---

*Industrial monitoring system combining buffer detection with human safety using YOLO technology.*
