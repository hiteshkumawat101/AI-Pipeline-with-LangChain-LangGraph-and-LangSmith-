#!/usr/bin/env python3
"""
Setup script for the AI Pipeline project.
This script helps with installation and initial configuration.
"""

import os
import sys
import subprocess
import shutil
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible."""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required")
        print(f"Current version: {sys.version}")
        return False
    
    print(f"✅ Python version: {sys.version.split()[0]}")
    return True

def install_dependencies():
    """Install required dependencies."""
    print("\n📦 Installing dependencies...")
    
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False

def setup_environment():
    """Set up environment configuration."""
    print("\n🔧 Setting up environment...")
    
    env_file = Path(".env")
    env_example = Path("env_example.txt")
    
    if env_file.exists():
        print("✅ .env file already exists")
        return True
    
    if not env_example.exists():
        print("❌ env_example.txt not found")
        return False
    
    try:
        # Copy example environment file
        shutil.copy(env_example, env_file)
        print("✅ Created .env file from template")
        print("⚠️  Please edit .env file with your API keys")
        return True
    except Exception as e:
        print(f"❌ Failed to create .env file: {e}")
        return False

def check_qdrant():
    """Check if Qdrant is available."""
    print("\n🔍 Checking Qdrant availability...")
    
    try:
        import qdrant_client
        client = qdrant_client.QdrantClient(host="localhost", port=6333)
        client.get_collections()
        print("✅ Qdrant is running on localhost:6333")
        return True
    except Exception:
        print("⚠️  Qdrant is not running on localhost:6333")
        print("   You can start it with: docker run -p 6333:6333 qdrant/qdrant")
        return False

def run_tests():
    """Run the test suite."""
    print("\n🧪 Running tests...")
    
    try:
        subprocess.check_call([sys.executable, "-m", "pytest", "test_ai_pipeline.py", "-v"])
        print("✅ All tests passed")
        return True
    except subprocess.CalledProcessError:
        print("❌ Some tests failed")
        return False

def main():
    """Main setup function."""
    print("🚀 AI Pipeline Setup")
    print("=" * 30)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        print("\nPlease install dependencies manually:")
        print("pip install -r requirements.txt")
        sys.exit(1)
    
    # Setup environment
    if not setup_environment():
        print("\nPlease create .env file manually")
        sys.exit(1)
    
    # Check Qdrant
    check_qdrant()
    
    # Run tests
    if not run_tests():
        print("\n⚠️  Tests failed, but setup completed")
    
    print("\n🎉 Setup completed successfully!")
    print("\nNext steps:")
    print("1. Edit .env file with your API keys")
    print("2. Start Qdrant (if not running)")
    print("3. Run the demo: python demo.py")
    print("4. Run the app: streamlit run streamlit_app.py")

if __name__ == "__main__":
    main()
