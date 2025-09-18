# Configuration management for Buffer Safety Monitor MLOps
import os
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

try:
    from pydantic_settings import BaseSettings
except ImportError:
    # Fallback for older pydantic versions
    from pydantic import BaseSettings


class ModelConfig(BaseModel):
    """Model configuration settings."""
    
    name: str = "yolo11n.pt"
    path: str = "models/"
    confidence_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    max_detections: int = Field(default=300, ge=1)


class CameraConfig(BaseModel):
    """Camera configuration settings."""
    
    ip_address: str = "192.168.0.130"
    username: str = "admin" 
    password: str = "password"  # Should be loaded from env
    port: int = 554
    stream_path: str = "Streaming/channels/101"
    
    @property
    def rtsp_url(self) -> str:
        """Generate RTSP URL from config."""
        return f"rtsp://{self.username}:{self.password}@{self.ip_address}:{self.port}/{self.stream_path}"


class ProcessingConfig(BaseModel):
    """Video processing configuration."""
    
    fps: int = 30
    output_format: str = "mp4v"
    video_codec: str = "H264"
    enable_display: bool = False
    save_output: bool = True
    output_path: str = "outputs/"


class MLOpsConfig(BaseModel):
    """MLOps specific configuration."""
    
    experiment_tracking: bool = True
    model_registry: str = "mlflow"
    logging_level: str = "INFO"
    metrics_collection: bool = True
    model_validation: bool = True
    auto_deployment: bool = False


class Settings(BaseSettings):
    """Main application settings."""
    
    # Environment
    environment: str = Field(default="development", env="ENVIRONMENT")
    debug: bool = Field(default=False, env="DEBUG")
    
    # Paths
    project_root: Path = Path(__file__).parent.parent.parent
    data_dir: Path = project_root / "data"
    models_dir: Path = project_root / "outputs" / "models"
    logs_dir: Path = project_root / "outputs" / "logs"
    
    # Component configs
    model: ModelConfig = ModelConfig()
    camera: CameraConfig = CameraConfig()
    processing: ProcessingConfig = ProcessingConfig()
    mlops: MLOpsConfig = MLOpsConfig()
    
    # Security
    camera_password: Optional[str] = Field(default=None, env="CAMERA_PASSWORD")
    
    # MLFlow
    mlflow_tracking_uri: str = Field(default="./mlruns", env="MLFLOW_TRACKING_URI")
    mlflow_experiment_name: str = Field(default="buffer-safety-monitor", env="MLFLOW_EXPERIMENT_NAME")
    
    # Weights & Biases
    wandb_project: str = Field(default="buffer-safety-monitor", env="WANDB_PROJECT")
    wandb_entity: Optional[str] = Field(default=None, env="WANDB_ENTITY")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"  # Allow extra fields from environment
    
    def __post_init__(self):
        """Post initialization setup."""
        # Override camera password from env if provided
        if self.camera_password:
            self.camera.password = self.camera_password
        
        # Ensure directories exist
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)


# Global settings instance
settings = Settings()