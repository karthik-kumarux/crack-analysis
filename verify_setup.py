import sys
from pathlib import Path

print("=" * 60)
print("CRACK DETECTION PROJECT - SETUP VERIFICATION")
print("=" * 60)

print(f"\n✓ Python version: {sys.version.split()[0]}")

# Check critical files
checks = [
    ("data.yaml", Path("yolov8_latest/data.yaml")),
    ("Dataset folder", Path("yolov8_latest/dataset")),
    ("Train images folder", Path("yolov8_latest/dataset/train/images")),
    ("Val images folder", Path("yolov8_latest/dataset/val/images")),
    ("Pre-trained model", Path("models/crack_detector_v8m4/weights/best.pt")),
    ("Training script", Path("model_train.py")),
    ("Test script", Path("model_test.py")),
    ("Streamlit app", Path("streamlit_app.py")),
    ("Requirements file", Path("requirements.txt")),
    ("README documentation", Path("README.md")),
]

print("\n📁 FILE & FOLDER VERIFICATION:")
print("-" * 60)
all_good = True
for name, path in checks:
    exists = path.exists()
    status = "✓" if exists else "✗"
    print(f"{status} {name:25} {path}")
    if not exists:
        all_good = False

# Check model size
model_path = Path("models/crack_detector_v8m4/weights/best.pt")
if model_path.exists():
    size_mb = model_path.stat().st_size / (1024 * 1024)
    print(f"\n📊 Model size: {size_mb:.2f} MB")

# Check dependencies
print("\n📦 CHECKING DEPENDENCIES:")
print("-" * 60)
dependencies = ["streamlit", "ultralytics", "cv2", "PIL", "numpy", "torch"]
for dep in dependencies:
    try:
        __import__(dep)
        print(f"✓ {dep:20} installed")
    except ImportError:
        print(f"✗ {dep:20} NOT INSTALLED")
        all_good = False

print("\n" + "=" * 60)
if all_good:
    print("✓ ALL CHECKS PASSED! Project is ready to use.")
    print("\nTo run the app: streamlit run streamlit_app.py")
else:
    print("✗ Some checks failed. Please review the issues above.")
print("=" * 60)
