# Logging utilities for Buffer Safety Monitor MLOps
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

from ..config.settings import settings


def setup_logging(
    log_level: str = "INFO",
    log_file: Optional[str] = None,
    format_string: Optional[str] = None
) -> logging.Logger:
    """
    Setup comprehensive logging for the application.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional log file path
        format_string: Custom format string for logs
    
    Returns:
        Configured logger instance
    """
    # Create logger
    logger = logging.getLogger("buffer_safety_monitor")
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Default format
    if format_string is None:
        format_string = (
            "%(asctime)s - %(name)s - %(levelname)s - "
            "%(filename)s:%(lineno)d - %(message)s"
        )
    
    formatter = logging.Formatter(format_string)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, log_level.upper()))
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file is None:
        # Create default log file with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = settings.logs_dir / f"buffer_safety_monitor_{timestamp}.log"
    
    # Ensure log directory exists
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(getattr(logging, log_level.upper()))
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    # Log initial configuration
    logger.info(f"Logging initialized - Level: {log_level}, File: {log_file}")
    logger.info(f"Environment: {settings.environment}")
    
    return logger


class PerformanceLogger:
    """Performance monitoring and logging."""
    
    def __init__(self, logger: logging.Logger):
        self.logger = logger
        self.metrics = {}
        self.start_times = {}
    
    def start_timer(self, operation: str):
        """Start timing an operation."""
        self.start_times[operation] = datetime.now()
        self.logger.debug(f"Started timing: {operation}")
    
    def end_timer(self, operation: str) -> float:
        """End timing an operation and return duration."""
        if operation not in self.start_times:
            self.logger.warning(f"Timer not started for operation: {operation}")
            return 0.0
        
        duration = (datetime.now() - self.start_times[operation]).total_seconds()
        self.metrics[f"{operation}_duration"] = duration
        self.logger.info(f"Operation '{operation}' completed in {duration:.3f} seconds")
        
        del self.start_times[operation]
        return duration
    
    def log_metric(self, name: str, value: float, unit: str = ""):
        """Log a performance metric."""
        self.metrics[name] = value
        unit_str = f" {unit}" if unit else ""
        self.logger.info(f"Metric - {name}: {value:.3f}{unit_str}")
    
    def get_metrics(self) -> dict:
        """Get all collected metrics."""
        return self.metrics.copy()
    
    def reset_metrics(self):
        """Reset all collected metrics."""
        self.metrics.clear()
        self.start_times.clear()


class SafetyLogger:
    """Safety-specific logging for buffer monitoring."""
    
    def __init__(self, logger: logging.Logger):
        self.logger = logger
        self.safety_events = []
    
    def log_safety_event(self, event_type: str, details: dict):
        """Log a safety-related event."""
        timestamp = datetime.now().isoformat()
        event = {
            "timestamp": timestamp,
            "type": event_type,
            "details": details
        }
        
        self.safety_events.append(event)
        
        # Log with appropriate level based on event type
        if event_type in ["human_detected", "unauthorized_access"]:
            self.logger.warning(f"SAFETY EVENT - {event_type}: {details}")
        elif event_type in ["buffer_occupied", "buffer_available"]:
            self.logger.info(f"BUFFER STATUS - {event_type}: {details}")
        else:
            self.logger.info(f"EVENT - {event_type}: {details}")
    
    def log_detection_results(self, results: dict):
        """Log detection results."""
        self.logger.debug(f"Detection results: {results}")
        
        # Log safety-critical information
        if results.get("human_count", 0) > 0:
            self.log_safety_event("human_detected", {
                "count": results["human_count"],
                "confidence": results.get("max_confidence", 0.0)
            })
        
        if results.get("occupied_slots", 0) > 0:
            self.log_safety_event("buffer_occupied", {
                "occupied": results["occupied_slots"],
                "available": results.get("available_slots", 0),
                "total": results.get("total_slots", 0)
            })
    
    def get_safety_events(self) -> list:
        """Get all safety events."""
        return self.safety_events.copy()


# Global logger instance
logger = setup_logging(
    log_level=settings.mlops.logging_level,
    log_file=None  # Will use default timestamp-based filename
)

# Performance and safety loggers
performance_logger = PerformanceLogger(logger)
safety_logger = SafetyLogger(logger)