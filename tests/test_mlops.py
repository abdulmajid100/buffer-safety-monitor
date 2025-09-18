# Tests for MLOps utilities
import pytest
from unittest.mock import Mock, patch, MagicMock
import tempfile
import os

from src.buffer_safety_monitor.utils.mlops import ExperimentTracker, ModelRegistry


class TestExperimentTracker:
    """Test experiment tracking functionality."""
    
    @patch('src.buffer_safety_monitor.utils.mlops.mlflow')
    @patch('src.buffer_safety_monitor.utils.mlops.wandb')
    def test_initialization(self, mock_wandb, mock_mlflow):
        """Test experiment tracker initialization."""
        mock_mlflow.get_experiment_by_name.return_value = None
        mock_mlflow.create_experiment.return_value = "test_experiment_id"
        mock_wandb.api.api_key = "test_key"
        mock_wandb.init.return_value = Mock()
        
        tracker = ExperimentTracker()
        
        assert tracker.experiment_id == "test_experiment_id"
        mock_mlflow.set_tracking_uri.assert_called_once()
        mock_wandb.init.assert_called_once()
    
    @patch('src.buffer_safety_monitor.utils.mlops.mlflow')
    def test_start_run(self, mock_mlflow):
        """Test starting a tracking run."""
        mock_run = Mock()
        mock_run.info.run_id = "test_run_id"
        mock_mlflow.start_run.return_value = mock_run
        mock_mlflow.get_experiment_by_name.return_value = None
        mock_mlflow.create_experiment.return_value = "test_experiment_id"
        
        tracker = ExperimentTracker()
        run_id = tracker.start_run("test_run")
        
        assert run_id == "test_run_id"
        mock_mlflow.start_run.assert_called_with(
            experiment_id="test_experiment_id",
            run_name="test_run"
        )
    
    @patch('src.buffer_safety_monitor.utils.mlops.mlflow')
    def test_log_params(self, mock_mlflow):
        """Test parameter logging."""
        mock_mlflow.get_experiment_by_name.return_value = None
        mock_mlflow.create_experiment.return_value = "test_experiment_id"
        
        tracker = ExperimentTracker()
        params = {"param1": "value1", "param2": 2}
        tracker.log_params(params)
        
        mock_mlflow.log_params.assert_called_once_with(params)
    
    @patch('src.buffer_safety_monitor.utils.mlops.mlflow')
    def test_log_metrics(self, mock_mlflow):
        """Test metrics logging."""
        mock_mlflow.get_experiment_by_name.return_value = None
        mock_mlflow.create_experiment.return_value = "test_experiment_id"
        
        tracker = ExperimentTracker()
        metrics = {"accuracy": 0.95, "loss": 0.1}
        tracker.log_metrics(metrics, step=100)
        
        assert mock_mlflow.log_metric.call_count == 2


class TestModelRegistry:
    """Test model registry functionality."""
    
    @patch('src.buffer_safety_monitor.utils.mlops.MlflowClient')
    @patch('src.buffer_safety_monitor.utils.mlops.mlflow')
    def test_register_model(self, mock_mlflow, mock_client_class):
        """Test model registration."""
        mock_client = Mock()
        mock_client_class.return_value = mock_client
        
        registry = ModelRegistry()
        registry.register_model("path/to/model", "test_model", "v1.0")
        
        mock_mlflow.sklearn.log_model.assert_called_once()
    
    @patch('src.buffer_safety_monitor.utils.mlops.MlflowClient')
    def test_get_latest_model(self, mock_client_class):
        """Test getting latest model version."""
        mock_client = Mock()
        mock_version = Mock()
        mock_version.source = "path/to/latest/model"
        mock_client.get_latest_versions.return_value = [mock_version]
        mock_client_class.return_value = mock_client
        
        registry = ModelRegistry()
        latest_path = registry.get_latest_model("test_model")
        
        assert latest_path == "path/to/latest/model"
        mock_client.get_latest_versions.assert_called_once_with(
            "test_model", stages=["Production", "Staging"]
        )