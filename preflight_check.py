"""
Crack Detection Project - Pre-Flight Checklist
Run this before starting to ensure everything is set up correctly.
"""

import sys
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major >= 3 and version.minor >= 8:
        print(f"✓ Python {version.major}.{version.minor}.{version.micro} (Compatible)")
        return True
    else:
        print(f"✗ Python {version.major}.{version.minor}.{version.micro} (Need Python 3.8+)")
        return False

def check_virtual_environment():
    """Check if running in virtual environment"""
    in_venv = sys.prefix != sys.base_prefix
    if in_venv:
        print("✓ Virtual environment activated")
        return True
    else:
        print("⚠ Not in virtual environment (Recommended to use one)")
        return True  # Not critical

def check_dependencies():
    """Check if all required packages are installed"""
    required = {
        "streamlit": "Streamlit",
        "ultralytics": "Ultralytics YOLO",
        "cv2": "OpenCV",
        "PIL": "Pillow",
        "numpy": "NumPy",
        "torch": "PyTorch"
    }
    
    all_installed = True
    for module, name in required.items():
        try:
            __import__(module)
            print(f"✓ {name:20} installed")
        except ImportError:
            print(f"✗ {name:20} NOT INSTALLED")
            all_installed = False
    
    return all_installed

def check_project_files():
    """Check if all required project files exist"""
    required_files = {
        "README.md": "Documentation",
        "requirements.txt": "Dependencies list",
        "model_train.py": "Training script",
        "model_test.py": "Testing script",
        "streamlit_app.py": "Web application",
        "yolov8_latest/data.yaml": "Dataset config"
    }
    
    all_exist = True
    for file_path, description in required_files.items():
        if Path(file_path).exists():
            print(f"✓ {description:20} ({file_path})")
        else:
            print(f"✗ {description:20} MISSING: {file_path}")
            all_exist = False
    
    return all_exist

def check_model():
    """Check if trained model exists"""
    model_path = Path("models/crack_detector_v8m4/weights/best.pt")
    if model_path.exists():
        size_mb = model_path.stat().st_size / (1024 * 1024)
        print(f"✓ Pre-trained model exists ({size_mb:.2f} MB)")
        return True
    else:
        print("✗ Pre-trained model NOT FOUND")
        print("  → You need to train a model first or download one")
        return False

def check_dataset():
    """Check if dataset folders exist"""
    train_images = Path("yolov8_latest/dataset/train/images")
    val_images = Path("yolov8_latest/dataset/val/images")
    
    train_exists = train_images.exists()
    val_exists = val_images.exists()
    
    if train_exists and val_exists:
        # Count images
        train_count = len(list(train_images.glob("*.[jp][pn][g]")))
        val_count = len(list(val_images.glob("*.[jp][pn][g]")))
        print(f"✓ Dataset folders exist")
        print(f"  → Training images: {train_count}")
        print(f"  → Validation images: {val_count}")
        return True
    else:
        print("⚠ Dataset folders missing (Only needed for training)")
        return True  # Not critical for running app

def main():
    print("╔" + "═" * 58 + "╗")
    print("║" + " " * 12 + "CRACK DETECTION PRE-FLIGHT CHECKLIST" + " " * 10 + "║")
    print("╚" + "═" * 58 + "╝")
    
    checks = [
        ("Python Version", check_python_version),
        ("Virtual Environment", check_virtual_environment),
        ("Dependencies", check_dependencies),
        ("Project Files", check_project_files),
        ("Trained Model", check_model),
        ("Dataset", check_dataset)
    ]
    
    results = []
    for section, check_func in checks:
        print(f"\n📋 {section}:")
        print("-" * 60)
        results.append(check_func())
    
    print("\n" + "═" * 60)
    
    if all(results[:5]):  # Critical checks (all except dataset)
        print("✅ ALL CRITICAL CHECKS PASSED!")
        print("\n🚀 You're ready to go!")
        print("\nNext steps:")
        print("  1. Run the app:       streamlit run streamlit_app.py")
        print("  2. Read docs:         README.md")
        print("  3. Quick reference:   QUICKSTART.md")
    else:
        print("⚠️  SOME CHECKS FAILED")
        print("\n📖 Please follow the setup instructions in README.md")
        print("\nCommon fixes:")
        print("  • Missing packages:   pip install -r requirements.txt")
        print("  • No model:          Train one or use pre-trained model")
        print("  • Wrong Python:      Install Python 3.8 or higher")
    
    print("═" * 60)

if __name__ == "__main__":
    main()
