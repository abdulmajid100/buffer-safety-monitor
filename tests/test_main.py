# Tests for main monitoring system
import pytest
from unittest.mock import Mock, patch, MagicMock
import numpy as np
import cv2
import json
import tempfile
from pathlib import Path

from src.buffer_safety_monitor.main import BufferSafetyMonitor


class TestBufferSafetyMonitor:
    """Test the main monitoring system."""
    
    @patch('src.buffer_safety_monitor.main.YOLO')
    @patch('src.buffer_safety_monitor.utils.mlops.experiment_tracker')
    def test_initialization(self, mock_tracker, mock_yolo):
        """Test monitor initialization."""
        mock_model = Mock()
        mock_yolo.return_value = mock_model
        mock_tracker.start_run.return_value = "test_run_id"
        
        monitor = BufferSafetyMonitor()
        
        assert monitor.model == mock_model
        assert monitor.frame_count == 0
        assert isinstance(monitor.metrics, dict)
    
    @patch('src.buffer_safety_monitor.main.YOLO')
    @patch('src.buffer_safety_monitor.utils.mlops.experiment_tracker')
    def test_extract_detections(self, mock_tracker, mock_yolo):
        """Test detection extraction from YOLO results."""
        # Create mock YOLO results
        mock_results = Mock()
        mock_box = Mock()
        mock_box.cls = [0]  # person class
        mock_box.conf = [0.8]
        mock_box.xyxy = [np.array([100, 100, 200, 200])]
        
        mock_results.boxes = [mock_box]
        mock_model = Mock()
        mock_yolo.return_value = mock_model
        mock_tracker.start_run.return_value = "test_run_id"
        
        monitor = BufferSafetyMonitor()
        detections = monitor._extract_detections(mock_results)
        
        assert detections["total_detections"] == 1
        assert detections["human_count"] == 1
        assert detections["max_confidence"] == 0.8
        assert len(detections["detections"]) == 1
    
    def test_process_regions(self, sample_regions):
        """Test region processing for occupancy detection."""
        # Create mock detections
        detections = {
            "detections": [
                {
                    "class_id": 0,  # person
                    "confidence": 0.8,
                    "bbox": [150, 150, 180, 180]  # Inside first region
                }
            ]
        }
        
        with patch('src.buffer_safety_monitor.main.YOLO'):
            monitor = BufferSafetyMonitor()
            monitor.regions = sample_regions
            
            frame = np.zeros((500, 500, 3), dtype=np.uint8)
            results = monitor._process_regions(frame, detections)
        
        assert results["total_regions"] == 2
        assert results["occupied_regions"] == 1
        assert results["available_regions"] == 1
        assert results["safety_violations"] == 1  # person in region
    
    @patch('src.buffer_safety_monitor.main.cv2.VideoCapture')
    def test_setup_camera(self, mock_video_capture):
        """Test camera setup."""
        mock_cap = Mock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FRAME_WIDTH: 1920,
            cv2.CAP_PROP_FRAME_HEIGHT: 1080,
            cv2.CAP_PROP_FPS: 30
        }.get(prop, 0)
        mock_video_capture.return_value = mock_cap
        
        with patch('src.buffer_safety_monitor.main.YOLO'):
            monitor = BufferSafetyMonitor()
            success = monitor._setup_camera()
        
        assert success is True
        assert monitor.width == 1920
        assert monitor.height == 1080
        assert monitor.fps == 30
    
    def test_update_metrics(self):
        """Test metrics updating."""
        with patch('src.buffer_safety_monitor.main.YOLO'):
            monitor = BufferSafetyMonitor()
            
            results = {
                "total_detections": 5,
                "human_count": 2,
                "processing_time": 0.1
            }
            
            monitor._update_metrics(results)
        
        assert monitor.metrics["frames_processed"] == 1
        assert monitor.metrics["detections_count"] == 5
        assert monitor.metrics["human_detections"] == 2
        assert monitor.metrics["avg_processing_time"] == 0.1
    
    def test_annotate_frame(self, sample_regions):
        """Test frame annotation."""
        # Create test frame
        frame = np.zeros((500, 500, 3), dtype=np.uint8)
        
        # Mock YOLO results
        mock_yolo_results = Mock()
        mock_yolo_results.boxes = None
        mock_yolo_results.plot.return_value = frame
        
        # Region results
        region_results = {
            "region_status": [
                {"region_id": 0, "occupied": True, "safety_violation": False},
                {"region_id": 1, "occupied": False, "safety_violation": False}
            ]
        }
        
        with patch('src.buffer_safety_monitor.main.YOLO'):
            monitor = BufferSafetyMonitor()
            monitor.regions = sample_regions
            monitor.frame_count = 100
            monitor.metrics = {"fps": 25.5}
            
            annotated = monitor._annotate_frame(frame, mock_yolo_results, region_results)
        
        # Verify frame was processed (should not be empty)
        assert annotated.shape == frame.shape
        # The actual annotation drawing would need cv2 mocking for full testing


class TestMainFunction:
    """Test the main entry point."""
    
    @patch('src.buffer_safety_monitor.main.BufferSafetyMonitor')
    def test_main_function(self, mock_monitor_class):
        """Test main function execution."""
        mock_monitor = Mock()
        mock_monitor_class.return_value = mock_monitor
        
        from src.buffer_safety_monitor.main import main
        
        main()
        
        mock_monitor_class.assert_called_once()
        mock_monitor.run.assert_called_once_with(duration=None)