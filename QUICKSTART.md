# 🚀 Quick Start Cheat Sheet

## For Beginners (Just Want to Use the App)

```bash
# 1. Clone and setup
git clone https://github.com/karthik-kumarux/crack-detection.git
cd crack-detection
python -m venv crackenv
crackenv\Scripts\Activate.ps1  # Windows PowerShell

# 2. Install packages
pip install -r requirements.txt

# 3. Run the app
streamlit run streamlit_app.py
# Opens at http://localhost:8501
```

---

## For Advanced Users (Train Your Own Model)

```bash
# 1. Prepare dataset in yolov8_latest/dataset/
#    - train/images/ and train/labels/
#    - val/images/ and val/labels/

# 2. Verify data.yaml points to dataset folders

# 3. Train the model
python model_train.py
# Takes 2-4 hours on GPU, 12-24 hours on CPU

# 4. Test the model
python model_test.py

# 5. Update streamlit_app.py with new model path

# 6. Run the app
streamlit run streamlit_app.py
```

---

## Common Commands

```bash
# Activate environment
crackenv\Scripts\Activate.ps1    # Windows PowerShell
crackenv\Scripts\activate.bat    # Windows CMD
source crackenv/bin/activate     # Linux/macOS

# Check setup
python verify_setup.py

# Train model (adjust parameters in model_train.py)
python model_train.py

# Test model performance
python model_test.py

# Run Streamlit app
streamlit run streamlit_app.py

# Deactivate environment
deactivate
```

---

## File Paths Reference

```
✓ Trained Model:     models/crack_detector_v8m4/weights/best.pt
✓ Dataset Config:    yolov8_latest/data.yaml
✓ Training Images:   yolov8_latest/dataset/train/images/
✓ Training Labels:   yolov8_latest/dataset/train/labels/
✓ Training Script:   model_train.py
✓ Testing Script:    model_test.py
✓ Web App:           streamlit_app.py
```

---

## Troubleshooting Quick Fixes

```bash
# Out of memory during training
# → Edit model_train.py, change batch=16 to batch=8 or batch=4

# Model not found error
# → Check model path in streamlit_app.py line 17

# Can't activate environment (Windows)
# → Run as Admin: Set-ExecutionPolicy RemoteSigned -Scope CurrentUser

# Import errors
pip install --force-reinstall "numpy<2" opencv-python ultralytics pillow

# Streamlit not opening
streamlit run streamlit_app.py --server.port 8501
```

---

## Training Parameters Explained

```python
epochs=100      # More = better accuracy, slower training
batch=16        # Higher = faster but needs more memory (GPU: 16-32, CPU: 4-8)
imgsz=640       # Larger = more detail, slower (640, 800, 1024)
patience=50     # Auto-stop if no improvement for 50 epochs
```

---

## Expected Training Time

| Hardware               | Time for 100 Epochs |
|-----------------------|---------------------|
| NVIDIA RTX 3060       | 2-4 hours           |
| NVIDIA GTX 1660       | 4-6 hours           |
| M1/M2 Mac             | 6-10 hours          |
| Intel i7 CPU          | 12-24 hours         |
| Intel i5 CPU          | 24-48 hours         |

---

## Performance Metrics Guide

```
mAP50 > 0.95  →  Outstanding
mAP50 > 0.90  →  Excellent
mAP50 > 0.80  →  Good
mAP50 < 0.70  →  Needs improvement (more data/training)
```

---

**For full documentation, see README.md**
