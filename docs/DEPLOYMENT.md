# MLOps Deployment Guide

This guide covers deployment strategies for the Buffer Safety Monitor MLOps system.

## Deployment Options

### 1. Local Development Deployment

For development and testing:

```bash
# Setup environment
python setup.py
source venv/bin/activate

# Configure environment
cp .env.example .env
# Edit .env with your settings

# Run locally
python src/buffer_safety_monitor/main.py
```

### 2. Docker Container Deployment

For production environments:

```bash
# Build container
docker build -t buffer-safety-monitor:latest .

# Run with environment file
docker run -d \
  --name buffer-monitor \
  --env-file .env \
  -v $(pwd)/outputs:/app/outputs \
  -v $(pwd)/config:/app/config \
  --restart unless-stopped \
  buffer-safety-monitor:latest
```

### 3. Automated Deployment

Using the provided deployment script:

```bash
# Create deployment configuration
python scripts/deploy.py create-config

# Deploy latest version
python scripts/deploy.py deploy --image-tag latest

# Check deployment status
python scripts/deploy.py status

# Rollback if needed
python scripts/deploy.py rollback
```

## Environment Configuration

### Required Environment Variables

```bash
# Camera Configuration
CAMERA_PASSWORD=your_camera_password
CAMERA_IP=192.168.0.130
CAMERA_USERNAME=admin

# MLOps Configuration
MLFLOW_TRACKING_URI=sqlite:///mlflow.db
WANDB_PROJECT=buffer-safety-monitor

# Application Configuration
ENVIRONMENT=production
LOG_LEVEL=INFO
```

## Monitoring and Health Checks

### Container Health

```bash
# Check container status
docker ps | grep buffer-monitor

# View logs
docker logs -f buffer-monitor

# Check health
python scripts/deploy.py status
```

### Performance Monitoring

- MLflow UI: `mlflow ui`
- Application logs: `outputs/logs/`
- Metrics dashboard: View in Weights & Biases

## Security Considerations

- Use environment variables for secrets
- Implement network security
- Regular security updates
- Audit logging enabled

## Troubleshooting

Common issues and solutions:

1. **Camera Connection**: Check network and credentials
2. **Model Loading**: Verify model file integrity
3. **Memory Issues**: Monitor resource usage
4. **Performance**: Optimize model and system settings

For detailed troubleshooting, see the full deployment documentation.