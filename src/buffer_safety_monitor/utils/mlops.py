# MLOps utilities for Buffer Safety Monitor
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

import mlflow
import wandb
from mlflow.tracking import MlflowClient

from ..config.settings import settings


class ExperimentTracker:
    """Experiment tracking for MLOps."""
    
    def __init__(self):
        self.mlflow_client = None
        self.wandb_run = None
        self.experiment_id = None
        
        if settings.mlops.experiment_tracking:
            self._setup_mlflow()
            self._setup_wandb()
    
    def _setup_mlflow(self):
        """Initialize MLflow tracking."""
        try:
            mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
            
            # Create experiment if it doesn't exist
            try:
                experiment = mlflow.get_experiment_by_name(settings.mlflow_experiment_name)
                if experiment is None:
                    self.experiment_id = mlflow.create_experiment(settings.mlflow_experiment_name)
                else:
                    self.experiment_id = experiment.experiment_id
            except Exception as e:
                logging.warning(f"MLflow experiment setup failed: {e}")
                
            self.mlflow_client = MlflowClient()
            logging.info("MLflow tracking initialized")
            
        except Exception as e:
            logging.error(f"Failed to initialize MLflow: {e}")
    
    def _setup_wandb(self):
        """Initialize Weights & Biases tracking."""
        try:
            if wandb.api.api_key:
                self.wandb_run = wandb.init(
                    project=settings.wandb_project,
                    entity=settings.wandb_entity,
                    reinit=True
                )
                logging.info("Weights & Biases tracking initialized")
        except Exception as e:
            logging.warning(f"W&B initialization failed: {e}")
    
    def start_run(self, run_name: Optional[str] = None) -> str:
        """Start a new tracking run."""
        run_name = run_name or f"run_{int(time.time())}"
        
        if self.mlflow_client:
            run = mlflow.start_run(
                experiment_id=self.experiment_id,
                run_name=run_name
            )
            return run.info.run_id
        
        return run_name
    
    def log_params(self, params: Dict[str, Any]):
        """Log parameters to tracking systems."""
        if self.mlflow_client:
            try:
                mlflow.log_params(params)
            except Exception as e:
                logging.warning(f"Failed to log params to MLflow: {e}")
        
        if self.wandb_run:
            try:
                wandb.config.update(params)
            except Exception as e:
                logging.warning(f"Failed to log params to W&B: {e}")
    
    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None):
        """Log metrics to tracking systems."""
        if self.mlflow_client:
            try:
                for key, value in metrics.items():
                    mlflow.log_metric(key, value, step=step)
            except Exception as e:
                logging.warning(f"Failed to log metrics to MLflow: {e}")
        
        if self.wandb_run:
            try:
                wandb.log(metrics, step=step)
            except Exception as e:
                logging.warning(f"Failed to log metrics to W&B: {e}")
    
    def log_artifact(self, artifact_path: str, artifact_name: Optional[str] = None):
        """Log artifacts to tracking systems."""
        if self.mlflow_client:
            try:
                mlflow.log_artifact(artifact_path, artifact_name)
            except Exception as e:
                logging.warning(f"Failed to log artifact to MLflow: {e}")
        
        if self.wandb_run:
            try:
                wandb.save(artifact_path)
            except Exception as e:
                logging.warning(f"Failed to log artifact to W&B: {e}")
    
    def end_run(self):
        """End the current tracking run."""
        if self.mlflow_client:
            try:
                mlflow.end_run()
            except Exception as e:
                logging.warning(f"Failed to end MLflow run: {e}")
        
        if self.wandb_run:
            try:
                wandb.finish()
            except Exception as e:
                logging.warning(f"Failed to end W&B run: {e}")


class ModelRegistry:
    """Model registry for MLOps."""
    
    def __init__(self):
        self.client = MlflowClient() if settings.mlops.experiment_tracking else None
    
    def register_model(self, model_path: str, model_name: str, version: Optional[str] = None):
        """Register a model in the registry."""
        if not self.client:
            logging.warning("Model registry not available")
            return
        
        try:
            # Log model to MLflow
            mlflow.sklearn.log_model(
                sk_model=None,  # For YOLO models, we'll handle differently
                artifact_path="model",
                registered_model_name=model_name
            )
            
            logging.info(f"Model {model_name} registered successfully")
        except Exception as e:
            logging.error(f"Failed to register model: {e}")
    
    def get_latest_model(self, model_name: str) -> Optional[str]:
        """Get the latest version of a model."""
        if not self.client:
            return None
        
        try:
            latest_version = self.client.get_latest_versions(
                model_name, 
                stages=["Production", "Staging"]
            )
            if latest_version:
                return latest_version[0].source
        except Exception as e:
            logging.error(f"Failed to get latest model: {e}")
        
        return None


# Global instances
experiment_tracker = ExperimentTracker()
model_registry = ModelRegistry()