#!/usr/bin/env python3
"""
Deployment script for Buffer Safety Monitor MLOps.
Handles model deployment, health checks, and rollback capabilities.
"""

import argparse
import json
import time
import requests
from pathlib import Path
import docker
import subprocess

from src.buffer_safety_monitor.config.settings import settings
from src.buffer_safety_monitor.utils.logging import logger


class DeploymentManager:
    """Manages deployment of the Buffer Safety Monitor system."""
    
    def __init__(self):
        self.docker_client = None
        self.container_name = "buffer-safety-monitor"
        self.image_name = "buffer-safety-monitor"
        self.deployment_config = {}
        
        try:
            self.docker_client = docker.from_env()
        except Exception as e:
            logger.warning(f"Docker client initialization failed: {e}")
    
    def deploy_container(self, image_tag: str = "latest", config_path: str = None) -> bool:
        """
        Deploy the Buffer Safety Monitor as a Docker container.
        
        Args:
            image_tag: Docker image tag to deploy
            config_path: Path to deployment configuration
            
        Returns:
            True if deployment successful, False otherwise
        """
        logger.info(f"Starting deployment of {self.image_name}:{image_tag}")
        
        try:
            # Load deployment configuration
            if config_path:
                self.deployment_config = self._load_deployment_config(config_path)
            
            # Stop existing container if running
            self._stop_existing_container()
            
            # Pull latest image
            logger.info("Pulling latest Docker image...")
            self.docker_client.images.pull(self.image_name, tag=image_tag)
            
            # Prepare environment variables
            env_vars = self._prepare_environment_variables()
            
            # Prepare volume mounts
            volumes = self._prepare_volumes()
            
            # Start new container
            logger.info("Starting new container...")
            container = self.docker_client.containers.run(
                f"{self.image_name}:{image_tag}",
                name=self.container_name,
                environment=env_vars,
                volumes=volumes,
                detach=True,
                restart_policy={"Name": "unless-stopped"},
                network_mode="host"  # For camera access
            )
            
            # Wait for container to be ready
            if self._wait_for_health_check():
                logger.info("Deployment successful ✅")
                self._log_deployment_event("deployment_success", {
                    "image_tag": image_tag,
                    "container_id": container.id[:12]
                })
                return True
            else:
                logger.error("Health check failed, rolling back...")
                self.rollback_deployment()
                return False
                
        except Exception as e:
            logger.error(f"Deployment failed: {e}")
            self._log_deployment_event("deployment_failed", {"error": str(e)})
            return False
    
    def _load_deployment_config(self, config_path: str) -> dict:
        """Load deployment configuration from file."""
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)
            logger.info(f"Loaded deployment config from {config_path}")
            return config
        except Exception as e:
            logger.warning(f"Failed to load deployment config: {e}")
            return {}
    
    def _stop_existing_container(self):
        """Stop and remove existing container if it exists."""
        try:
            existing_container = self.docker_client.containers.get(self.container_name)
            logger.info("Stopping existing container...")
            existing_container.stop(timeout=30)
            existing_container.remove()
            logger.info("Existing container stopped and removed")
        except docker.errors.NotFound:
            logger.info("No existing container found")
        except Exception as e:
            logger.warning(f"Failed to stop existing container: {e}")
    
    def _prepare_environment_variables(self) -> dict:
        """Prepare environment variables for container."""
        env_vars = {
            "ENVIRONMENT": "production",
            "PYTHONUNBUFFERED": "1",
            "CAMERA_PASSWORD": settings.camera_password or "default_password",
        }
        
        # Add custom environment variables from deployment config
        if "environment" in self.deployment_config:
            env_vars.update(self.deployment_config["environment"])
        
        return env_vars
    
    def _prepare_volumes(self) -> dict:
        """Prepare volume mounts for container."""
        volumes = {
            str(Path.cwd() / "outputs"): {"bind": "/app/outputs", "mode": "rw"},
            str(Path.cwd() / "config"): {"bind": "/app/config", "mode": "ro"},
        }
        
        # Add custom volumes from deployment config
        if "volumes" in self.deployment_config:
            volumes.update(self.deployment_config["volumes"])
        
        return volumes
    
    def _wait_for_health_check(self, timeout: int = 120) -> bool:
        """
        Wait for the application to pass health checks.
        
        Args:
            timeout: Maximum time to wait in seconds
            
        Returns:
            True if health check passes, False otherwise
        """
        logger.info("Waiting for health check...")
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            try:
                # Check if container is running
                container = self.docker_client.containers.get(self.container_name)
                if container.status != "running":
                    logger.warning(f"Container status: {container.status}")
                    time.sleep(5)
                    continue
                
                # Check container logs for successful startup
                logs = container.logs(tail=50).decode()
                if "Buffer Safety Monitor started successfully" in logs:
                    logger.info("Health check passed ✅")
                    return True
                
                # Check for error messages
                if "ERROR" in logs or "CRITICAL" in logs:
                    logger.error("Found errors in container logs")
                    logger.error(logs)
                    return False
                
                time.sleep(5)
                
            except Exception as e:
                logger.warning(f"Health check error: {e}")
                time.sleep(5)
        
        logger.error("Health check timeout")
        return False
    
    def rollback_deployment(self) -> bool:
        """
        Rollback to previous deployment.
        
        Returns:
            True if rollback successful, False otherwise
        """
        logger.info("Starting deployment rollback...")
        
        try:
            # Stop current container
            self._stop_existing_container()
            
            # Get previous image tag (simplified - in real scenario, maintain deployment history)
            previous_tag = "previous"  # This would come from deployment history
            
            # Deploy previous version
            success = self.deploy_container(image_tag=previous_tag)
            
            if success:
                logger.info("Rollback successful ✅")
                self._log_deployment_event("rollback_success", {"tag": previous_tag})
            else:
                logger.error("Rollback failed ❌")
                self._log_deployment_event("rollback_failed", {"tag": previous_tag})
            
            return success
            
        except Exception as e:
            logger.error(f"Rollback failed: {e}")
            self._log_deployment_event("rollback_failed", {"error": str(e)})
            return False
    
    def check_deployment_status(self) -> dict:
        """
        Check current deployment status.
        
        Returns:
            Dictionary containing deployment status information
        """
        status = {
            "container_running": False,
            "container_id": None,
            "image_tag": None,
            "health_status": "unknown",
            "uptime": 0,
            "logs": []
        }
        
        try:
            container = self.docker_client.containers.get(self.container_name)
            status["container_running"] = container.status == "running"
            status["container_id"] = container.id[:12]
            status["image_tag"] = container.image.tags[0] if container.image.tags else "unknown"
            
            if status["container_running"]:
                # Get container stats
                stats = container.stats(stream=False)
                started_at = container.attrs["State"]["StartedAt"]
                # Calculate uptime (simplified)
                status["uptime"] = "running"
                
                # Get recent logs
                logs = container.logs(tail=20).decode().split('\n')
                status["logs"] = [log for log in logs if log.strip()]
                
                # Determine health status from logs
                if any("ERROR" in log for log in status["logs"]):
                    status["health_status"] = "unhealthy"
                elif any("Buffer Safety Monitor started" in log for log in status["logs"]):
                    status["health_status"] = "healthy"
                else:
                    status["health_status"] = "starting"
            
        except docker.errors.NotFound:
            logger.info("Container not found")
        except Exception as e:
            logger.error(f"Failed to check deployment status: {e}")
            status["error"] = str(e)
        
        return status
    
    def _log_deployment_event(self, event_type: str, details: dict):
        """Log deployment events for audit trail."""
        event = {
            "timestamp": time.time(),
            "event_type": event_type,
            "details": details
        }
        
        # Save to deployment log file
        log_file = Path("outputs/logs/deployment.log")
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(log_file, 'a') as f:
            f.write(json.dumps(event) + '\n')
        
        logger.info(f"Deployment event logged: {event_type}")


def create_deployment_config():
    """Create a default deployment configuration file."""
    config = {
        "environment": {
            "CAMERA_IP": "192.168.0.130",
            "CAMERA_USERNAME": "admin",
            "ENABLE_MONITORING": "true",
            "LOG_LEVEL": "INFO"
        },
        "volumes": {
            "/host/path/to/models": {"bind": "/app/models", "mode": "ro"}
        },
        "health_check": {
            "timeout": 120,
            "retries": 3
        }
    }
    
    config_file = Path("config/deployment.json")
    config_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)
    
    logger.info(f"Default deployment config created: {config_file}")


def main():
    """Main deployment function."""
    parser = argparse.ArgumentParser(description="Deploy Buffer Safety Monitor")
    parser.add_argument("command", choices=["deploy", "rollback", "status", "create-config"], 
                       help="Deployment command")
    parser.add_argument("--image-tag", default="latest", help="Docker image tag to deploy")
    parser.add_argument("--config", help="Path to deployment configuration file")
    
    args = parser.parse_args()
    
    if args.command == "create-config":
        create_deployment_config()
        return
    
    deployment_manager = DeploymentManager()
    
    if args.command == "deploy":
        success = deployment_manager.deploy_container(args.image_tag, args.config)
        exit(0 if success else 1)
    
    elif args.command == "rollback":
        success = deployment_manager.rollback_deployment()
        exit(0 if success else 1)
    
    elif args.command == "status":
        status = deployment_manager.check_deployment_status()
        print(json.dumps(status, indent=2))
        exit(0)


if __name__ == "__main__":
    main()