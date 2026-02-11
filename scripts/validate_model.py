#!/usr/bin/env python3
"""
Model validation script for MLOps pipeline.
Validates the YOLO model performance and generates validation reports.
"""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import cv2
from ultralytics import YOLO

from src.buffer_safety_monitor.config.settings import settings
from src.buffer_safety_monitor.utils.logging import logger


def validate_model_performance(model_path: str, test_data_path: str = None) -> dict:
    """
    Validate model performance on test data.
    
    Args:
        model_path: Path to the YOLO model
        test_data_path: Path to test dataset (optional)
    
    Returns:
        Dictionary containing validation metrics
    """
    logger.info(f"Starting model validation for: {model_path}")
    
    try:
        # Load model
        model = YOLO(model_path)
        
        validation_results = {
            "model_path": model_path,
            "validation_timestamp": time.time(),
            "model_info": {},
            "performance_metrics": {},
            "inference_speed": {},
            "memory_usage": {},
            "status": "failed"
        }
        
        # Get model information
        validation_results["model_info"] = {
            "model_type": "YOLOv11",
            "input_size": getattr(model.model, 'args', {}).get('imgsz', [640, 640]),
            "num_classes": len(model.names) if hasattr(model, 'names') else 80,
            "model_size_mb": get_model_size(model_path)
        }
        
        # Inference speed test
        logger.info("Running inference speed tests...")
        speed_metrics = test_inference_speed(model)
        validation_results["inference_speed"] = speed_metrics
        
        # Memory usage test
        logger.info("Testing memory usage...")
        memory_metrics = test_memory_usage(model)
        validation_results["memory_usage"] = memory_metrics
        
        # Basic performance validation
        logger.info("Running basic performance validation...")
        performance_metrics = test_basic_performance(model)
        validation_results["performance_metrics"] = performance_metrics
        
        # Overall validation status
        validation_results["status"] = "passed" if validate_criteria(validation_results) else "failed"
        
        logger.info(f"Model validation completed with status: {validation_results['status']}")
        return validation_results
        
    except Exception as e:
        logger.error(f"Model validation failed: {e}")
        validation_results["status"] = "failed"
        validation_results["error"] = str(e)
        return validation_results


def get_model_size(model_path: str) -> float:
    """Get model file size in MB."""
    try:
        return Path(model_path).stat().st_size / (1024 * 1024)
    except:
        return 0.0


def test_inference_speed(model: YOLO, num_runs: int = 100) -> dict:
    """Test model inference speed."""
    # Create dummy input
    dummy_input = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    
    # Warmup runs
    for _ in range(10):
        model(dummy_input, verbose=False)
    
    # Timed runs
    start_time = time.time()
    for _ in range(num_runs):
        model(dummy_input, verbose=False)
    end_time = time.time()
    
    total_time = end_time - start_time
    avg_inference_time = total_time / num_runs
    fps = 1.0 / avg_inference_time
    
    return {
        "avg_inference_time_ms": avg_inference_time * 1000,
        "fps": fps,
        "total_test_time_s": total_time,
        "num_test_runs": num_runs
    }


def test_memory_usage(model: YOLO) -> dict:
    """Test model memory usage."""
    import psutil
    import gc
    
    # Get initial memory
    process = psutil.Process()
    initial_memory = process.memory_info().rss / (1024 * 1024)  # MB
    
    # Load model and run inference
    dummy_input = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    
    # Run multiple inferences to check for memory leaks
    for _ in range(50):
        model(dummy_input, verbose=False)
    
    peak_memory = process.memory_info().rss / (1024 * 1024)  # MB
    
    # Force garbage collection
    gc.collect()
    final_memory = process.memory_info().rss / (1024 * 1024)  # MB
    
    return {
        "initial_memory_mb": initial_memory,
        "peak_memory_mb": peak_memory,
        "final_memory_mb": final_memory,
        "memory_increase_mb": final_memory - initial_memory
    }


def test_basic_performance(model: YOLO) -> dict:
    """Test basic model performance."""
    # Create test images with known objects
    test_results = {
        "detection_tests": [],
        "confidence_tests": [],
        "overall_score": 0.0
    }
    
    # Test 1: Empty image (should have no detections)
    empty_image = np.zeros((640, 640, 3), dtype=np.uint8)
    results = model(empty_image, verbose=False)
    empty_detections = len(results[0].boxes) if results[0].boxes is not None else 0
    
    test_results["detection_tests"].append({
        "test_name": "empty_image",
        "expected_detections": 0,
        "actual_detections": empty_detections,
        "passed": empty_detections == 0
    })
    
    # Test 2: Random noise image (should have minimal detections)
    noise_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    results = model(noise_image, verbose=False)
    noise_detections = len(results[0].boxes) if results[0].boxes is not None else 0
    
    test_results["detection_tests"].append({
        "test_name": "noise_image",
        "expected_detections": "< 5",
        "actual_detections": noise_detections,
        "passed": noise_detections < 5
    })
    
    # Test 3: High contrast geometric shapes (should detect as objects)
    shapes_image = create_test_shapes_image()
    results = model(shapes_image, verbose=False)
    shapes_detections = len(results[0].boxes) if results[0].boxes is not None else 0
    
    test_results["detection_tests"].append({
        "test_name": "geometric_shapes",
        "expected_detections": "> 0",
        "actual_detections": shapes_detections,
        "passed": shapes_detections > 0
    })
    
    # Calculate overall score
    passed_tests = sum(1 for test in test_results["detection_tests"] if test["passed"])
    test_results["overall_score"] = passed_tests / len(test_results["detection_tests"])
    
    return test_results


def create_test_shapes_image() -> np.ndarray:
    """Create a test image with geometric shapes."""
    image = np.zeros((640, 640, 3), dtype=np.uint8)
    
    # Draw some rectangles and circles
    cv2.rectangle(image, (100, 100), (200, 200), (255, 255, 255), -1)
    cv2.circle(image, (400, 400), 50, (128, 128, 128), -1)
    cv2.rectangle(image, (300, 100), (500, 150), (200, 200, 200), -1)
    
    return image


def validate_criteria(validation_results: dict) -> bool:
    """
    Check if validation results meet acceptance criteria.
    
    Args:
        validation_results: Dictionary containing all validation metrics
    
    Returns:
        True if validation passes, False otherwise
    """
    criteria_passed = []
    
    # Speed criteria: Should process at least 10 FPS
    fps = validation_results.get("inference_speed", {}).get("fps", 0)
    speed_ok = fps >= 10.0
    criteria_passed.append(("fps_requirement", speed_ok, f"FPS: {fps:.2f} >= 10.0"))
    
    # Memory criteria: Should not use more than 2GB additional memory
    memory_increase = validation_results.get("memory_usage", {}).get("memory_increase_mb", 0)
    memory_ok = memory_increase < 2048  # 2GB
    criteria_passed.append(("memory_requirement", memory_ok, f"Memory increase: {memory_increase:.1f}MB < 2048MB"))
    
    # Model size criteria: Should be less than 100MB
    model_size = validation_results.get("model_info", {}).get("model_size_mb", 0)
    size_ok = model_size < 100
    criteria_passed.append(("size_requirement", size_ok, f"Model size: {model_size:.1f}MB < 100MB"))
    
    # Performance criteria: Should pass at least 80% of basic tests
    overall_score = validation_results.get("performance_metrics", {}).get("overall_score", 0)
    performance_ok = overall_score >= 0.8
    criteria_passed.append(("performance_requirement", performance_ok, f"Performance score: {overall_score:.2f} >= 0.8"))
    
    # Log criteria results
    for criterion, passed, message in criteria_passed:
        status = "PASS" if passed else "FAIL"
        logger.info(f"Validation criterion {criterion}: {status} - {message}")
    
    # Return True if all criteria pass
    return all(passed for _, passed, _ in criteria_passed)


def save_validation_report(validation_results: dict, output_path: str):
    """Save validation report to file."""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w') as f:
        json.dump(validation_results, f, indent=2)
    
    logger.info(f"Validation report saved to: {output_file}")


def main():
    """Main validation function."""
    parser = argparse.ArgumentParser(description="Validate YOLO model for MLOps pipeline")
    parser.add_argument("--model", default="yolo11n.pt", help="Path to YOLO model")
    parser.add_argument("--output", default="outputs/validation/model_validation.json", help="Output report path")
    parser.add_argument("--test-data", help="Path to test dataset (optional)")
    
    args = parser.parse_args()
    
    logger.info("Starting model validation pipeline...")
    
    # Run validation
    validation_results = validate_model_performance(args.model, args.test_data)
    
    # Save report
    save_validation_report(validation_results, args.output)
    
    # Exit with appropriate code
    if validation_results["status"] == "passed":
        logger.info("Model validation PASSED ✅")
        exit(0)
    else:
        logger.error("Model validation FAILED ❌")
        exit(1)


if __name__ == "__main__":
    main()