#!/usr/bin/env python3
"""
Setup script for Buffer Safety Monitor MLOps.
Initializes the project environment and dependencies.
"""

import os
import sys
import subprocess
from pathlib import Path


def run_command(command, description):
    """Run a shell command and handle errors."""
    print(f"📋 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False


def check_python_version():
    """Check if Python version is compatible."""
    print("🔍 Checking Python version...")
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required")
        return False
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} detected")
    return True


def create_virtual_environment():
    """Create a virtual environment if it doesn't exist."""
    venv_path = Path("venv")
    if venv_path.exists():
        print("📋 Virtual environment already exists")
        return True
    
    return run_command(
        f"{sys.executable} -m venv venv",
        "Creating virtual environment"
    )


def install_dependencies():
    """Install Python dependencies."""
    pip_cmd = "venv/bin/pip" if os.name != "nt" else "venv\\Scripts\\pip"
    
    commands = [
        (f"{pip_cmd} install --upgrade pip", "Upgrading pip"),
        (f"{pip_cmd} install -r requirements.txt", "Installing dependencies"),
    ]
    
    for command, description in commands:
        if not run_command(command, description):
            return False
    
    return True


def setup_directories():
    """Create necessary directories."""
    print("📋 Creating project directories...")
    
    directories = [
        "outputs/models",
        "outputs/logs", 
        "outputs/validation",
        "config",
        "data",
        "mlruns",
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    print("✅ Project directories created")
    return True


def setup_git_hooks():
    """Setup git pre-commit hooks."""
    hooks_dir = Path(".git/hooks")
    if not hooks_dir.exists():
        print("📋 Git repository not found, skipping git hooks setup")
        return True
    
    pre_commit_hook = hooks_dir / "pre-commit"
    
    hook_content = """#!/bin/bash
# Pre-commit hook for Buffer Safety Monitor

echo "Running pre-commit checks..."

# Run tests
python -m pytest tests/ -x --tb=short
if [ $? -ne 0 ]; then
    echo "❌ Tests failed. Commit aborted."
    exit 1
fi

# Run linting
python -m black --check src/
if [ $? -ne 0 ]; then
    echo "❌ Code formatting check failed. Run 'black src/' to fix."
    exit 1
fi

python -m flake8 src/
if [ $? -ne 0 ]; then
    echo "❌ Linting failed. Fix the issues and try again."
    exit 1
fi

echo "✅ Pre-commit checks passed"
"""
    
    try:
        with open(pre_commit_hook, 'w') as f:
            f.write(hook_content)
        
        # Make executable
        os.chmod(pre_commit_hook, 0o755)
        print("✅ Git pre-commit hook installed")
        return True
    except Exception as e:
        print(f"⚠️  Failed to setup git hooks: {e}")
        return True  # Non-critical failure


def copy_environment_file():
    """Copy example environment file."""
    env_example = Path(".env.example")
    env_file = Path(".env")
    
    if env_file.exists():
        print("📋 .env file already exists")
        return True
    
    if env_example.exists():
        try:
            import shutil
            shutil.copy(env_example, env_file)
            print("✅ Environment file created from template")
            print("📝 Please edit .env file with your configuration")
            return True
        except Exception as e:
            print(f"⚠️  Failed to copy environment file: {e}")
    
    return True


def run_initial_tests():
    """Run initial tests to verify setup."""
    print("📋 Running initial tests...")
    
    # Create a simple test to verify imports work
    test_command = """
python -c "
try:
    import sys
    sys.path.insert(0, 'src')
    from buffer_safety_monitor.config.settings import settings
    from buffer_safety_monitor.utils.logging import logger
    print('✅ Import test passed')
except Exception as e:
    print(f'❌ Import test failed: {e}')
    sys.exit(1)
"
"""
    
    return run_command(test_command, "Running import tests")


def main():
    """Main setup function."""
    print("🚀 Setting up Buffer Safety Monitor MLOps Environment")
    print("="*60)
    
    steps = [
        ("check_python_version", "Checking Python version"),
        ("create_virtual_environment", "Creating virtual environment"),
        ("install_dependencies", "Installing dependencies"),
        ("setup_directories", "Setting up directories"),
        ("copy_environment_file", "Setting up environment file"),
        ("setup_git_hooks", "Setting up git hooks"),
        ("run_initial_tests", "Running initial tests"),
    ]
    
    failed_steps = []
    
    for step_func, description in steps:
        print(f"\n📋 {description}...")
        if not globals()[step_func]():
            failed_steps.append(description)
    
    print("\n" + "="*60)
    
    if failed_steps:
        print("⚠️  Setup completed with some issues:")
        for step in failed_steps:
            print(f"  - {step}")
        print("\nPlease resolve these issues and run setup again if needed.")
    else:
        print("🎉 Setup completed successfully!")
        print("\nNext steps:")
        print("1. Edit .env file with your configuration")
        print("2. Activate virtual environment: source venv/bin/activate (Linux/Mac) or venv\\Scripts\\activate (Windows)")
        print("3. Run tests: python -m pytest tests/")
        print("4. Start monitoring: python src/buffer_safety_monitor/main.py")
    
    print("\n📚 For more information, see the README.md file")


if __name__ == "__main__":
    main()