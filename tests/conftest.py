# Test configuration for pytest
import pytest
import tempfile
import shutil
from pathlib import Path
import os

# Disable MLOps tracking for tests
os.environ["MLFLOW_TRACKING_URI"] = ""
os.environ["WANDB_MODE"] = "disabled"

@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests."""
    temp_path = Path(tempfile.mkdtemp())
    yield temp_path
    shutil.rmtree(temp_path)

@pytest.fixture
def sample_config():
    """Sample configuration for testing."""
    return {
        "model": {
            "name": "yolo11n.pt",
            "confidence_threshold": 0.5,
            "iou_threshold": 0.45
        },
        "camera": {
            "ip_address": "192.168.1.100",
            "username": "test",
            "password": "test"
        },
        "processing": {
            "fps": 30,
            "save_output": False,
            "enable_display": False
        }
    }

@pytest.fixture
def sample_regions():
    """Sample regions data for testing."""
    return [
        {
            "points": [[100, 100], [200, 100], [200, 200], [100, 200]]
        },
        {
            "points": [[300, 300], [400, 300], [400, 400], [300, 400]]
        }
    ]

@pytest.fixture(autouse=True)
def mock_settings():
    """Mock settings to disable MLOps tracking in tests."""
    from unittest.mock import patch
    
    with patch('src.buffer_safety_monitor.config.settings.settings') as mock_settings:
        mock_settings.mlops.experiment_tracking = False
        mock_settings.model.name = "yolo11n.pt"
        mock_settings.model.path = "models/"
        mock_settings.model.confidence_threshold = 0.5
        mock_settings.model.iou_threshold = 0.45
        mock_settings.camera.ip_address = "192.168.1.100"
        yield mock_settings