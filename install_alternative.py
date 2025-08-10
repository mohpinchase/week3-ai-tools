#!/usr/bin/env python3
"""
Alternative Installation Script for AI/ML Assignment - Week 3
This script handles the distutils issue and provides multiple installation options.
"""

import subprocess
import sys
import os
import platform

def run_command(command, description, check=True):
    """Run a command and handle errors"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=check, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ {description} completed successfully")
            return True
        else:
            print(f"⚠️ {description} completed with warnings: {result.stderr}")
            return True  # Continue even with warnings
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed:")
        print(f"Error: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is compatible"""
    print("🐍 Checking Python version...")
    version = sys.version_info
    print(f"Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"❌ Python 3.8+ required. Current version: {version.major}.{version.minor}")
        return False
    
    if version.major == 3 and version.minor >= 12:
        print("⚠️ Python 3.12+ detected. Some packages may need alternative installation.")
    
    print(f"✅ Python version is compatible")
    return True

def install_setuptools_first():
    """Install setuptools first to avoid distutils issues"""
    print("📦 Installing setuptools and wheel first...")
    
    commands = [
        "python -m pip install --upgrade pip",
        "python -m pip install --upgrade setuptools wheel",
    ]
    
    for cmd in commands:
        if not run_command(cmd, f"Running: {cmd}"):
            return False
    
    return True

def install_core_packages():
    """Install core packages one by one to avoid conflicts"""
    print("📦 Installing core packages...")
    
    core_packages = [
        "numpy>=1.21.0",
        "pandas>=1.3.0", 
        "matplotlib>=3.5.0",
        "seaborn>=0.11.0",
        "scikit-learn>=1.0.0",
    ]
    
    for package in core_packages:
        if not run_command(f"pip install {package}", f"Installing {package}"):
            print(f"⚠️ Failed to install {package}, continuing...")
    
    return True

def install_tensorflow():
    """Install TensorFlow with fallback options"""
    print("🧠 Installing TensorFlow...")
    
    # Try CPU version first (more compatible)
    if run_command("pip install tensorflow-cpu>=2.10.0", "Installing TensorFlow CPU"):
        print("✅ TensorFlow CPU installed successfully")
        return True
    
    # Fallback to regular TensorFlow
    if run_command("pip install tensorflow>=2.10.0", "Installing TensorFlow"):
        print("✅ TensorFlow installed successfully")
        return True
    
    print("❌ Failed to install TensorFlow")
    return False

def install_spacy():
    """Install spaCy with language model"""
    print("📚 Installing spaCy...")
    
    if not run_command("pip install spacy>=3.4.0", "Installing spaCy"):
        return False
    
    # Download language model
    if not run_command("python -m spacy download en_core_web_sm", "Downloading spaCy model"):
        print("⚠️ Failed to download spaCy model, but spaCy is installed")
        return True
    
    return True

def install_web_packages():
    """Install web and visualization packages"""
    print("🌐 Installing web packages...")
    
    web_packages = [
        "streamlit>=1.20.0",
        "plotly>=5.0.0",
        "flask>=2.0.0",
        "jupyter>=1.0.0"
    ]
    
    for package in web_packages:
        if not run_command(f"pip install {package}", f"Installing {package}"):
            print(f"⚠️ Failed to install {package}, continuing...")
    
    return True

def test_imports():
    """Test if all required packages can be imported"""
    print("🧪 Testing imports...")
    
    required_packages = [
        'numpy',
        'pandas', 
        'scikit-learn',
        'matplotlib',
        'seaborn',
        'tensorflow',
        'spacy',
        'streamlit',
        'plotly'
    ]
    
    failed_imports = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package}")
        except ImportError as e:
            print(f"❌ {package}: {e}")
            failed_imports.append(package)
    
    if failed_imports:
        print(f"\n⚠️ Failed to import: {', '.join(failed_imports)}")
        print("Some packages may need manual installation.")
        return False
    
    print("✅ All packages imported successfully")
    return True

def create_directories():
    """Create necessary directories"""
    print("📁 Creating directories...")
    
    directories = [
        'generated_visualizations',
        'models',
        'data'
    ]
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"✅ Created directory: {directory}")
        else:
            print(f"✅ Directory exists: {directory}")
    
    return True

def run_quick_tests():
    """Run quick tests to verify everything works"""
    print("🧪 Running quick tests...")
    
    try:
        # Test basic functionality
        import numpy as np
        import pandas as pd
        from sklearn.datasets import load_iris
        
        iris = load_iris()
        print(f"✅ Iris dataset loaded: {iris.data.shape}")
        
        # Test tensorflow
        import tensorflow as tf
        print(f"✅ TensorFlow version: {tf.__version__}")
        
        # Test spacy
        try:
            import spacy
            nlp = spacy.load("en_core_web_sm")
            doc = nlp("Hello world!")
            print(f"✅ spaCy test: {len(doc)} tokens")
        except:
            print("⚠️ spaCy model not available, but spaCy is installed")
        
        return True
        
    except Exception as e:
        print(f"❌ Quick test failed: {e}")
        return False

def main():
    """Main installation function"""
    print("🚀 AI/ML Assignment - Week 3 Alternative Installation")
    print("=" * 60)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Install setuptools first
    if not install_setuptools_first():
        print("❌ Failed to install setuptools")
        sys.exit(1)
    
    # Install core packages
    if not install_core_packages():
        print("⚠️ Some core packages failed to install")
    
    # Install TensorFlow
    if not install_tensorflow():
        print("❌ Failed to install TensorFlow")
        print("You may need to install it manually or use a different version")
    
    # Install spaCy
    if not install_spacy():
        print("❌ Failed to install spaCy")
    
    # Install web packages
    if not install_web_packages():
        print("⚠️ Some web packages failed to install")
    
    # Test imports
    if not test_imports():
        print("⚠️ Some packages failed to import")
    
    # Create directories
    if not create_directories():
        print("❌ Failed to create directories")
        sys.exit(1)
    
    # Run quick tests
    if not run_quick_tests():
        print("⚠️ Quick tests failed")
    
    print("\n" + "=" * 60)
    print("🎉 Installation completed!")
    print("=" * 60)
    
    print("\n📋 Next steps:")
    print("1. Run Task 1: python task1_iris_classification.py")
    print("2. Run Task 2: python task2_mnist_cnn.py")
    print("3. Run Task 3: python task3_nlp_spacy.py")
    print("4. Run Bonus: streamlit run bonus_streamlit_app.py")
    
    print("\n🔧 If you encounter issues:")
    print("- Try installing packages individually: pip install package_name")
    print("- For TensorFlow issues, try: pip install tensorflow-cpu")
    print("- For spaCy issues, try: python -m spacy download en_core_web_sm")
    print("- Check the README.md troubleshooting section")

if __name__ == "__main__":
    main()
