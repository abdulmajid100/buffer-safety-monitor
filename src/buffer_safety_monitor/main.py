# Refactored Buffer Safety Monitor with MLOps integration
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from .config.settings import settings
from .utils.logging import logger, performance_logger, safety_logger
from .utils.mlops import experiment_tracker, model_registry


class BufferSafetyMonitor:
    """
    Enhanced Buffer Safety Monitor with MLOps capabilities.
    
    Monitors buffer zones and human safety using YOLO object detection
    with comprehensive logging, experiment tracking, and monitoring.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the Buffer Safety Monitor.
        
        Args:
            config_path: Optional path to custom configuration file
        """
        self.config = settings
        self.model = None
        self.cap = None
        self.video_writer = None
        self.regions = []
        self.frame_count = 0
        self.start_time = time.time()
        
        # MLOps tracking
        self.run_id = None
        self.metrics = {
            "frames_processed": 0,
            "detections_count": 0,
            "human_detections": 0,
            "buffer_occupancy_changes": 0,
            "avg_processing_time": 0.0,
            "fps": 0.0
        }
        
        logger.info("Initializing Buffer Safety Monitor with MLOps")
        self._initialize_model()
        self._load_regions()
        self._setup_mlops()
    
    def _initialize_model(self):
        """Initialize the YOLO model."""
        try:
            performance_logger.start_timer("model_initialization")
            
            model_path = Path(self.config.model.path) / self.config.model.name
            
            # Check if model exists locally, otherwise download
            if not model_path.exists():
                logger.info(f"Model not found at {model_path}, downloading...")
                model_path = self.config.model.name
            
            self.model = YOLO(str(model_path))
            
            duration = performance_logger.end_timer("model_initialization")
            logger.info(f"YOLO model loaded successfully in {duration:.3f} seconds")
            
        except Exception as e:
            logger.error(f"Failed to initialize model: {e}")
            raise
    
    def _load_regions(self):
        """Load monitoring regions from JSON file."""
        try:
            regions_file = Path("bounding_boxes.json")
            if regions_file.exists():
                with open(regions_file, 'r') as f:
                    self.regions = json.load(f)
                logger.info(f"Loaded {len(self.regions)} monitoring regions")
            else:
                logger.warning("No regions file found, using empty regions list")
                self.regions = []
                
        except Exception as e:
            logger.error(f"Failed to load regions: {e}")
            self.regions = []
    
    def _setup_mlops(self):
        """Setup MLOps tracking and monitoring."""
        if self.config.mlops.experiment_tracking:
            self.run_id = experiment_tracker.start_run(
                run_name=f"buffer_monitor_{int(time.time())}"
            )
            
            # Log configuration parameters
            config_params = {
                "model_name": self.config.model.name,
                "confidence_threshold": self.config.model.confidence_threshold,
                "iou_threshold": self.config.model.iou_threshold,
                "camera_ip": self.config.camera.ip_address,
                "fps": self.config.processing.fps,
                "regions_count": len(self.regions)
            }
            
            experiment_tracker.log_params(config_params)
            logger.info("MLOps tracking initialized")
    
    def _setup_camera(self) -> bool:
        """Setup camera connection."""
        try:
            performance_logger.start_timer("camera_setup")
            
            rtsp_url = self.config.camera.rtsp_url
            logger.info(f"Connecting to camera: {self.config.camera.ip_address}")
            
            self.cap = cv2.VideoCapture(rtsp_url)
            
            if not self.cap.isOpened():
                logger.error("Failed to open camera stream")
                return False
            
            # Get video properties
            self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or self.config.processing.fps
            
            logger.info(f"Camera connected - Resolution: {self.width}x{self.height}, FPS: {self.fps}")
            
            performance_logger.end_timer("camera_setup")
            return True
            
        except Exception as e:
            logger.error(f"Camera setup failed: {e}")
            return False
    
    def _setup_video_writer(self):
        """Setup video writer for output."""
        if self.config.processing.save_output:
            try:
                output_path = Path(self.config.processing.output_path)
                output_path.mkdir(parents=True, exist_ok=True)
                
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                video_file = output_path / f"buffer_monitor_{timestamp}.mp4"
                
                fourcc = cv2.VideoWriter_fourcc(*self.config.processing.video_codec)
                self.video_writer = cv2.VideoWriter(
                    str(video_file),
                    fourcc,
                    self.fps,
                    (self.width, self.height)
                )
                
                logger.info(f"Video writer setup - Output: {video_file}")
                
            except Exception as e:
                logger.error(f"Failed to setup video writer: {e}")
                self.video_writer = None
    
    def _process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Process a single frame for object detection and safety monitoring.
        
        Args:
            frame: Input frame from camera
            
        Returns:
            Tuple of (annotated_frame, detection_results)
        """
        performance_logger.start_timer("frame_processing")
        
        # Run YOLO detection
        results = self.model(
            frame,
            conf=self.config.model.confidence_threshold,
            iou=self.config.model.iou_threshold,
            max_det=self.config.model.max_detections
        )
        
        # Extract detection information
        detection_results = self._extract_detections(results[0])
        
        # Process regions and safety
        region_results = self._process_regions(frame, detection_results)
        
        # Annotate frame
        annotated_frame = self._annotate_frame(frame, results[0], region_results)
        
        # Combine results
        final_results = {
            **detection_results,
            **region_results,
            "frame_number": self.frame_count
        }
        
        # Log safety events
        safety_logger.log_detection_results(final_results)
        
        processing_time = performance_logger.end_timer("frame_processing")
        final_results["processing_time"] = processing_time
        
        return annotated_frame, final_results
    
    def _extract_detections(self, results) -> Dict[str, Any]:
        """Extract detection information from YOLO results."""
        boxes = results.boxes
        detections = {
            "total_detections": len(boxes) if boxes is not None else 0,
            "human_count": 0,
            "vehicle_count": 0,
            "other_count": 0,
            "max_confidence": 0.0,
            "detections": []
        }
        
        if boxes is not None:
            for box in boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                bbox = box.xyxy[0].tolist()
                
                detection_info = {
                    "class_id": class_id,
                    "confidence": confidence,
                    "bbox": bbox
                }
                
                detections["detections"].append(detection_info)
                detections["max_confidence"] = max(detections["max_confidence"], confidence)
                
                # Count by category (assuming COCO classes)
                if class_id == 0:  # person
                    detections["human_count"] += 1
                elif class_id in [2, 3, 5, 7]:  # vehicles
                    detections["vehicle_count"] += 1
                else:
                    detections["other_count"] += 1
        
        return detections
    
    def _process_regions(self, frame: np.ndarray, detections: Dict[str, Any]) -> Dict[str, Any]:
        """Process monitoring regions for occupancy and safety."""
        region_results = {
            "total_regions": len(self.regions),
            "occupied_regions": 0,
            "available_regions": 0,
            "safety_violations": 0,
            "region_status": []
        }
        
        for i, region in enumerate(self.regions):
            region_occupied = False
            safety_violation = False
            
            # Check if any detections overlap with this region
            region_points = np.array(region["points"], dtype=np.int32)
            
            for detection in detections["detections"]:
                bbox = detection["bbox"]
                center_x = (bbox[0] + bbox[2]) / 2
                center_y = (bbox[1] + bbox[3]) / 2
                
                # Check if detection center is inside region
                if cv2.pointPolygonTest(region_points, (center_x, center_y), False) >= 0:
                    region_occupied = True
                    
                    # Check for safety violations (humans in restricted areas)
                    if detection["class_id"] == 0:  # person
                        safety_violation = True
            
            region_status = {
                "region_id": i,
                "occupied": region_occupied,
                "safety_violation": safety_violation
            }
            
            region_results["region_status"].append(region_status)
            
            if region_occupied:
                region_results["occupied_regions"] += 1
            else:
                region_results["available_regions"] += 1
                
            if safety_violation:
                region_results["safety_violations"] += 1
        
        return region_results
    
    def _annotate_frame(self, frame: np.ndarray, yolo_results, region_results: Dict[str, Any]) -> np.ndarray:
        """Annotate frame with detection and region information."""
        annotated_frame = frame.copy()
        
        # Draw YOLO detections
        if yolo_results.boxes is not None:
            annotated_frame = yolo_results.plot()
        
        # Draw regions
        for i, (region, status) in enumerate(zip(self.regions, region_results["region_status"])):
            points = np.array(region["points"], dtype=np.int32)
            
            # Color based on status
            if status["safety_violation"]:
                color = (0, 0, 255)  # Red for safety violation
            elif status["occupied"]:
                color = (0, 255, 255)  # Yellow for occupied
            else:
                color = (0, 255, 0)  # Green for available
            
            cv2.polylines(annotated_frame, [points], True, color, 2)
            
            # Add region label
            cv2.putText(
                annotated_frame,
                f"Region {i}: {'VIOLATION' if status['safety_violation'] else 'OCCUPIED' if status['occupied'] else 'AVAILABLE'}",
                (points[0][0], points[0][1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )
        
        # Add metrics overlay
        self._add_metrics_overlay(annotated_frame, region_results)
        
        return annotated_frame
    
    def _add_metrics_overlay(self, frame: np.ndarray, results: Dict[str, Any]):
        """Add metrics overlay to frame."""
        y_offset = 30
        
        metrics_text = [
            f"Frame: {self.frame_count}",
            f"FPS: {self.metrics['fps']:.1f}",
            f"Regions: {results['occupied_regions']}/{results['total_regions']} occupied",
            f"Safety Violations: {results['safety_violations']}",
            f"Humans Detected: {results.get('human_count', 0)}"
        ]
        
        for text in metrics_text:
            cv2.putText(
                frame,
                text,
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )
            y_offset += 25
    
    def _update_metrics(self, results: Dict[str, Any]):
        """Update tracking metrics."""
        self.metrics["frames_processed"] += 1
        self.metrics["detections_count"] += results.get("total_detections", 0)
        self.metrics["human_detections"] += results.get("human_count", 0)
        
        # Calculate FPS
        elapsed_time = time.time() - self.start_time
        self.metrics["fps"] = self.metrics["frames_processed"] / elapsed_time if elapsed_time > 0 else 0
        
        # Update average processing time
        processing_time = results.get("processing_time", 0)
        current_avg = self.metrics["avg_processing_time"]
        self.metrics["avg_processing_time"] = (
            (current_avg * (self.metrics["frames_processed"] - 1) + processing_time) /
            self.metrics["frames_processed"]
        )
        
        # Log metrics to MLOps systems every 100 frames
        if self.frame_count % 100 == 0:
            experiment_tracker.log_metrics(self.metrics, step=self.frame_count)
    
    def run(self, duration: Optional[int] = None):
        """
        Run the buffer safety monitoring system.
        
        Args:
            duration: Optional duration in seconds to run monitoring
        """
        logger.info("Starting Buffer Safety Monitor")
        
        if not self._setup_camera():
            logger.error("Failed to setup camera, exiting")
            return
        
        self._setup_video_writer()
        
        try:
            start_time = time.time()
            
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    logger.warning("Failed to read frame, retrying...")
                    continue
                
                self.frame_count += 1
                
                # Process frame
                annotated_frame, results = self._process_frame(frame)
                
                # Update metrics
                self._update_metrics(results)
                
                # Save frame
                if self.video_writer:
                    self.video_writer.write(annotated_frame)
                
                # Display frame
                if self.config.processing.enable_display:
                    cv2.imshow("Buffer Safety Monitor", annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                # Check duration limit
                if duration and (time.time() - start_time) > duration:
                    logger.info(f"Monitoring duration {duration}s completed")
                    break
                
        except KeyboardInterrupt:
            logger.info("Monitoring stopped by user")
        except Exception as e:
            logger.error(f"Error during monitoring: {e}")
        finally:
            self._cleanup()
    
    def _cleanup(self):
        """Cleanup resources."""
        logger.info("Cleaning up resources...")
        
        if self.cap:
            self.cap.release()
        
        if self.video_writer:
            self.video_writer.release()
        
        cv2.destroyAllWindows()
        
        # Log final metrics
        final_metrics = {
            **self.metrics,
            "total_runtime": time.time() - self.start_time
        }
        
        experiment_tracker.log_metrics(final_metrics)
        experiment_tracker.end_run()
        
        logger.info(f"Monitoring session completed - Processed {self.frame_count} frames")
        logger.info(f"Final metrics: {final_metrics}")


def main():
    """Main entry point for the buffer safety monitor."""
    try:
        monitor = BufferSafetyMonitor()
        monitor.run(duration=None)  # Run indefinitely
    except Exception as e:
        logger.error(f"Failed to start monitoring: {e}")
        raise


if __name__ == "__main__":
    main()