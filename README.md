# Industrial Buffer Detection & Safety Monitoring System

Real-time buffer region monitoring with human detection using YOLO11 for industrial safety and empty/occupied detection in manufacturing environments, now with comprehensive MLOps capabilities.

## 🚀 MLOps Features

This repository implements a production-ready MLOps pipeline including:

- **Experiment Tracking**: MLflow and Weights & Biases integration
- **Model Management**: Automated model versioning and registry
- **CI/CD Pipeline**: GitHub Actions with testing, linting, and deployment
- **Containerization**: Docker support for scalable deployment
- **Monitoring**: Real-time performance and safety metrics
- **Configuration Management**: Environment-based configuration with validation
- **Testing**: Comprehensive test suite with coverage reporting
- **Code Quality**: Automated formatting, linting, and type checking

## 📁 Project Structure

```
buffer-safety-monitor/
├── .github/workflows/          # CI/CD pipeline definitions
├── src/buffer_safety_monitor/  # Main application code
│   ├── config/                 # Configuration management
│   ├── utils/                  # Utilities (logging, MLOps)
│   └── main.py                 # Enhanced monitoring system
├── tests/                      # Test suite
├── scripts/                    # Deployment and validation scripts
├── config/                     # Configuration files
├── outputs/                    # Model outputs and logs
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Container definition
├── pyproject.toml             # Project configuration
└── setup.py                   # Environment setup script
```

## 🛠️ Quick Start

### 1. Environment Setup

```bash
# Clone and setup
git clone <repository-url>
cd buffer-safety-monitor
python setup.py  # Automated setup

# Manual setup alternative
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

### 2. Configuration

```bash
# Copy and edit environment configuration
cp .env.example .env
# Edit .env with your camera credentials and preferences
```

### 3. Run the System

```bash
# MLOps-enhanced version
python src/buffer_safety_monitor/main.py

# Legacy compatibility
python src/main.py
```

## 📊 MLOps Components

### Experiment Tracking

**MLflow Integration:**
- Automatic experiment logging
- Parameter and metric tracking
- Model artifact management
- Model registry for versioning

**Weights & Biases:**
- Advanced experiment visualization
- Real-time metric monitoring
- Team collaboration features

### Model Management

```bash
# Validate model performance
python scripts/validate_model.py --model yolo11n.pt

# Check validation results
cat outputs/validation/model_validation.json
```

### Deployment

```bash
# Deploy with Docker
python scripts/deploy.py deploy --image-tag latest

# Check deployment status
python scripts/deploy.py status

# Rollback if needed
python scripts/deploy.py rollback
```

### Monitoring & Logging

The system provides comprehensive monitoring:

- **Performance Metrics**: FPS, processing time, memory usage
- **Safety Events**: Human detection, buffer occupancy changes
- **System Health**: Container status, error rates
- **Compliance Logs**: Audit trail for safety events

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test categories
pytest tests/ -m "unit"        # Unit tests only
pytest tests/ -m "integration" # Integration tests only
```

## 🔧 Configuration

### Camera Configuration
```yaml
camera:
  ip_address: "192.168.0.130"
  username: "admin"
  password: "your_password"  # Set via CAMERA_PASSWORD env var
  port: 554
```

### Model Configuration
```yaml
model:
  name: "yolo11n.pt"
  confidence_threshold: 0.5
  iou_threshold: 0.45
  max_detections: 300
```

### MLOps Configuration
```yaml
mlops:
  experiment_tracking: true
  model_registry: "mlflow"
  logging_level: "INFO"
  metrics_collection: true
```

## 🐳 Docker Deployment

### Build and Run

```bash
# Build image
docker build -t buffer-safety-monitor .

# Run container
docker run -d \
  --name buffer-monitor \
  -e CAMERA_PASSWORD=your_password \
  -v $(pwd)/outputs:/app/outputs \
  buffer-safety-monitor
```

### Production Deployment

```bash
# Using deployment script
python scripts/deploy.py create-config  # Create deployment config
python scripts/deploy.py deploy --config config/deployment.json
```

## 📈 Monitoring Dashboard

The system logs metrics to multiple systems:

- **MLflow UI**: `mlflow ui --host 0.0.0.0`
- **Weights & Biases**: Visit your W&B project dashboard
- **Container Logs**: `docker logs buffer-monitor`
- **Log Files**: Check `outputs/logs/` directory

## 🔍 Model Validation

Automated model validation includes:

- **Performance Tests**: Inference speed (>10 FPS requirement)
- **Memory Tests**: Memory usage (<2GB increase requirement)
- **Accuracy Tests**: Basic detection capability verification
- **Size Tests**: Model file size (<100MB requirement)

## 🚨 Safety Features

Enhanced safety monitoring includes:

- **Human Detection**: Real-time human presence monitoring
- **Buffer Occupancy**: Industrial buffer zone status tracking
- **Safety Violations**: Alerts for unauthorized access
- **Compliance Logging**: Audit trail for safety events
- **Emergency Responses**: Automated alert systems

## 🔄 CI/CD Pipeline

The GitHub Actions pipeline automatically:

1. **Test**: Runs test suite on multiple Python versions
2. **Lint**: Code quality checks (black, flake8, mypy)
3. **Build**: Docker image creation
4. **Deploy**: Production deployment (on main branch)
5. **Validate**: Model performance validation

## 📚 API Documentation

### Core Classes

**BufferSafetyMonitor**: Main monitoring system
- `run(duration=None)`: Start monitoring
- `_process_frame(frame)`: Process single frame
- `_update_metrics(results)`: Update tracking metrics

**ExperimentTracker**: MLOps experiment tracking
- `start_run(name)`: Begin experiment run
- `log_metrics(metrics)`: Log performance metrics
- `log_params(params)`: Log configuration parameters

## 🛡️ Security Considerations

- Camera credentials via environment variables
- No hardcoded passwords in code
- Container security best practices
- Audit logging for compliance
- Access control for sensitive endpoints

## 🤝 Contributing

1. Fork the repository
2. Create feature branch: `git checkout -b feature/amazing-feature`
3. Run tests: `pytest tests/`
4. Commit changes: `git commit -m 'Add amazing feature'`
5. Push to branch: `git push origin feature/amazing-feature`
6. Submit pull request

## 📋 Requirements

- Python 3.8+
- OpenCV 4.8+
- Ultralytics YOLO 8.0+
- Docker (for containerized deployment)
- MLflow (for experiment tracking)
- RTSP-compatible camera

## 🔗 Related Documentation

- [YOLO Documentation](https://docs.ultralytics.com/)
- [MLflow Documentation](https://mlflow.org/docs/)
- [Docker Documentation](https://docs.docker.com/)
- [Pytest Documentation](https://docs.pytest.org/)

## 📄 License

This project maintains the original license structure while adding MLOps capabilities.

---

*Industrial monitoring system combining buffer detection with human safety using YOLO technology, enhanced with production-ready MLOps capabilities.*
