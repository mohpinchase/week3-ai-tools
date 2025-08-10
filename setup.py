#!/usr/bin/env python3
"""
Setup script for AI/ML Assignment - Week 3
This script automates the installation and setup process.
"""

import subprocess
import sys
import os
import platform

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed:")
        print(f"Error: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is compatible"""
    print("🐍 Checking Python version...")
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"❌ Python 3.8+ required. Current version: {version.major}.{version.minor}")
        return False
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} is compatible")
    return True

def install_requirements():
    """Install Python requirements"""
    print("📦 Installing Python packages...")
    
    # Upgrade pip first
    if not run_command("python -m pip install --upgrade pip", "Upgrading pip"):
        return False
    
    # Install requirements
    if not run_command("pip install -r requirements.txt", "Installing requirements"):
        return False
    
    return True

def install_spacy_model():
    """Install spaCy language model"""
    print("📚 Installing spaCy language model...")
    
    # Check if spaCy is installed
    try:
        import spacy
        print("✅ spaCy is installed")
    except ImportError:
        print("❌ spaCy not found. Installing...")
        if not run_command("pip install spacy", "Installing spaCy"):
            return False
    
    # Download spaCy model
    if not run_command("python -m spacy download en_core_web_sm", "Downloading spaCy model"):
        return False
    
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
        print(f"\n❌ Failed to import: {', '.join(failed_imports)}")
        return False
    
    print("✅ All packages imported successfully")
    return True

def test_spacy_model():
    """Test if spaCy model loads correctly"""
    print("🧪 Testing spaCy model...")
    
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm")
        doc = nlp("This is a test sentence.")
        print("✅ spaCy model loaded successfully")
        return True
    except Exception as e:
        print(f"❌ spaCy model test failed: {e}")
        return False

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
    
    # Test basic functionality
    try:
        import numpy as np
        import pandas as pd
        from sklearn.datasets import load_iris
        
        # Test iris dataset
        iris = load_iris()
        print(f"✅ Iris dataset loaded: {iris.data.shape}")
        
        # Test tensorflow
        import tensorflow as tf
        print(f"✅ TensorFlow version: {tf.__version__}")
        
        # Test spacy
        import spacy
        nlp = spacy.load("en_core_web_sm")
        doc = nlp("Hello world!")
        print(f"✅ spaCy test: {len(doc)} tokens")
        
        return True
        
    except Exception as e:
        print(f"❌ Quick test failed: {e}")
        return False

def main():
    """Main setup function"""
    print("🚀 AI/ML Assignment - Week 3 Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Install requirements
    if not install_requirements():
        print("❌ Failed to install requirements")
        sys.exit(1)
    
    # Install spaCy model
    if not install_spacy_model():
        print("❌ Failed to install spaCy model")
        sys.exit(1)
    
    # Test imports
    if not test_imports():
        print("❌ Import test failed")
        sys.exit(1)
    
    # Test spaCy model
    if not test_spacy_model():
        print("❌ spaCy model test failed")
        sys.exit(1)
    
    # Create directories
    if not create_directories():
        print("❌ Failed to create directories")
        sys.exit(1)
    
    # Run quick tests
    if not run_quick_tests():
        print("❌ Quick tests failed")
        sys.exit(1)
    
    print("\n" + "=" * 50)
    print("🎉 Setup completed successfully!")
    print("=" * 50)
    
    print("\n📋 Next steps:")
    print("1. Run Task 1: python task1_iris_classification.py")
    print("2. Run Task 2: python task2_mnist_cnn.py")
    print("3. Run Task 3: python task3_nlp_spacy.py")
    print("4. Run Bonus: streamlit run bonus_streamlit_app.py")
    
    print("\n📚 Documentation:")
    print("- README.md: Complete assignment overview")
    print("- part1_theoretical_answers.md: Theoretical answers")
    print("- part3_ethics_optimization.md: Ethics and optimization")
    
    print("\n🔧 Troubleshooting:")
    print("- If you encounter issues, check the README.md troubleshooting section")
    print("- For GPU issues, consider installing tensorflow-cpu")
    print("- For memory issues, reduce batch sizes in the scripts")

if __name__ == "__main__":
    main()
