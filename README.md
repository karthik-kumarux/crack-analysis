# 🔍 Crack Detection Project

A production-ready deep learning system for detecting and analyzing cracks in infrastructure using YOLOv8. This project provides an interactive Streamlit web interface with real-time crack detection, measurement capabilities, and severity classification.

## ✨ Key Features

- 🎯 **Real-time Crack Detection** - Powered by YOLOv8 neural network
- 📏 **Precise Measurements** - Calculate crack dimensions in pixels and millimeters
- 🎚️ **Scale Calibration** - Use reference objects for accurate real-world measurements
- 📊 **Severity Classification** - Automatic assessment based on crack width
- 🖼️ **Visual Annotations** - Clear bounding boxes with confidence scores
- 🌐 **Web Interface** - User-friendly Streamlit app for easy deployment

## 🧠 Model Specifications

- **Architecture**: YOLOv8 (You Only Look Once v8)
- **Task**: Object Detection
- **Classes**: 2 (crack, non-cracked)
- **Trained Model**: `models/crack_detector_v8m4/weights/best.pt` (49.63 MB)
- **Training**: 100 epochs on custom infrastructure dataset
- **Input Size**: 640×640 pixels

## 📁 Project Structure

```
crack_detection_project/
│
├── 📱 streamlit_app.py           # Main web application
├── 🏋️ model_train.py             # Training script
├── 🧪 model_test.py              # Evaluation script
├── 📋 requirements.txt           # Python dependencies
├── 🚫 .gitignore                 # Git ignore rules
├── 📖 README.md                  # This documentation
│
├── 🎯 models/                    # Trained models folder
│   └── crack_detector_v8m4/
│       └── weights/
│           └── best.pt          # ⭐ Pre-trained model (49.63 MB)
│
├── 📊 yolov8_latest/             # Dataset configuration
│   ├── data.yaml                # Dataset paths and classes
│   └── dataset/
│       ├── train/               # Training data
│       │   ├── images/          # Training images
│       │   └── labels/          # YOLO format labels (.txt)
│       ├── val/                 # Validation data
│       │   ├── images/
│       │   └── labels/
│       └── test/                # Test data
│           ├── images/
│           └── labels/
│
└── 🛠️ scripts/
    └── split_images_train_val.py  # Dataset splitting utility
```

---

## 🚀 Quick Start Guide for Beginners

### Prerequisites

Before starting, ensure you have:
- **Python 3.8 or higher** (Python 3.11 recommended)
- **Windows/Linux/macOS** (scripts work on all platforms)
- **8GB RAM minimum** (16GB recommended for training)
- **GPU (optional)** - NVIDIA GPU with CUDA for faster training

### ⚙️ Installation

### ⚙️ Installation

#### Step 1: Clone the Repository

Open your terminal/command prompt and run:

```bash
git clone https://github.com/karthik-kumarux/crack-detection.git
cd crack-detection
```

#### Step 2: Create a Virtual Environment

**What is a virtual environment?** It's an isolated Python environment that keeps project dependencies separate from your system Python.

**Windows:**
```bash
python -m venv crackenv
```

**Linux/macOS:**
```bash
python3 -m venv crackenv
```

#### Step 3: Activate the Virtual Environment

**Windows (PowerShell):**
```bash
crackenv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```bash
crackenv\Scripts\activate.bat
```

**Linux/macOS:**
```bash
source crackenv/bin/activate
```

✅ **You'll know it's activated** when you see `(crackenv)` at the beginning of your command prompt.

#### Step 4: Install Required Packages

```bash
pip install -r requirements.txt
```

This installs:
- `streamlit` - Web interface framework
- `ultralytics` - YOLOv8 library
- `opencv-python` - Image processing
- `pillow` - Image handling
- `numpy` - Numerical operations
- `torch` & `torchvision` - Deep learning framework

**Installation time:** 2-5 minutes depending on internet speed.

---

## 🎯 How to Run the Application (Use Existing Model)

If you just want to **use the pre-trained model** for crack detection:

### Step 1: Start the Streamlit App

```bash
streamlit run streamlit_app.py
```

### Step 2: Open in Browser

The app will automatically open at:
```
http://localhost:8501
```

If it doesn't open automatically, copy the URL from the terminal and paste it in your browser.

### Step 3: Upload and Analyze Images

1. **Upload Image** - Click "Browse files" or drag-and-drop your image
2. **Set Scale (Optional)** - If you have a reference object with known dimensions
3. **Detect Cracks** - Click "Detect Cracks" button
4. **View Results** - See detections with measurements and confidence scores
5. **Download** - Save the annotated image with detected cracks

**Supported formats:** JPG, JPEG, PNG

---

## 🏋️ How to Train Your Own Model (Advanced)

Want to train with your own crack dataset? Follow these detailed steps:

### Step 1: Prepare Your Dataset

#### 1.1 Collect Images
- Take photos of cracks and non-cracked surfaces
- **Minimum**: 500 images (250 per class)
- **Recommended**: 1,000+ images for better accuracy
- Use consistent lighting and angles

#### 1.2 Label Your Images

You need YOLO format labels. Each image needs a `.txt` file with the same name.

**Label format:** `<class_id> <x_center> <y_center> <width> <height>`
- All values are normalized (0.0 to 1.0)
- Example: `0 0.5 0.5 0.3 0.2` (crack at center, 30% width, 20% height)

**Recommended tools for labeling:**
- [LabelImg](https://github.com/tzutalin/labelImg) - Free, YOLO format support
- [Roboflow](https://roboflow.com/) - Online tool with auto-labeling
- [CVAT](https://www.cvat.ai/) - Professional annotation tool

#### 1.3 Organize Dataset

Place your labeled data in this structure:

```
yolov8_latest/dataset/
├── train/
│   ├── images/
│   │   ├── crack001.jpg
│   │   ├── crack002.jpg
│   │   └── ...
│   └── labels/
│       ├── crack001.txt
│       ├── crack002.txt
│       └── ...
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

**Split ratios:**
- Training: 70-80% of images
- Validation: 10-20% of images
- Test: 10% of images

### Step 2: Configure Dataset File

Open `yolov8_latest/data.yaml` and verify these settings:

```yaml
train: dataset/train/images
val: dataset/val/images
test: dataset/test/images

nc: 2  # number of classes
names:
  0: crack
  1: non cracked
```

### Step 3: Configure Training Parameters

Open `model_train.py` to understand the settings:

```python
model = YOLO("yolov8n.pt")  # Pretrained base model (auto-downloads)

model.train(
    data=str(data_yaml),      # Path to data.yaml
    epochs=100,                # Training cycles (more = better, slower)
    imgsz=640,                 # Image size (640 is standard)
    batch=16,                  # Images per batch (reduce if out of memory)
    device=device,             # Auto-detected: GPU or CPU
    name="crack_detector_v8",  # Output folder name
    patience=50,               # Stop if no improvement for 50 epochs
    save=True,                 # Save checkpoints
    plots=True                 # Generate performance graphs
)
```

**Parameter tuning tips:**
- **epochs**: Start with 100, increase to 200-300 for better accuracy
- **batch**: 
  - GPU with 8GB VRAM: 16-32
  - GPU with 4GB VRAM: 8
  - CPU: 4-8
- **imgsz**: Larger = more accurate but slower (640, 800, 1024)

### Step 4: Start Training

```bash
python model_train.py
```

**What happens during training:**
1. Downloads `yolov8n.pt` base model (first time only)
2. Scans and validates your dataset
3. Starts training epochs with progress bar
4. Saves checkpoints automatically
5. Generates performance metrics

**Expected output:**
```
Downloading yolov8n.pt...
Scanning dataset... 1000 images, 0 errors found
Epoch 1/100: 100%|███████| loss: 1.234
Epoch 2/100: 100%|███████| loss: 1.102
...
Training complete! Results saved to models/crack_detector_v8/
```

### Step 5: Monitor Training Progress

Training creates `models/crack_detector_v8/` with:
- `weights/best.pt` - Best performing model ⭐ **Use this!**
- `weights/last.pt` - Latest checkpoint
- `results.png` - Loss curves and metrics
- `confusion_matrix.png` - Classification performance
- `results.csv` - Numerical metrics per epoch

**Training time estimates:**
- **GPU (NVIDIA RTX 3060)**: 2-4 hours (100 epochs)
- **CPU (Intel i7)**: 12-24 hours (100 epochs)
- **M1/M2 Mac**: 6-10 hours (100 epochs)

### Step 6: Use Your Trained Model

After training finishes:

1. **Find your model**: `models/crack_detector_v8/weights/best.pt`

2. **Update the app** to use your new model:

   Open `streamlit_app.py` and change line 17:
   ```python
   # Change from:
   model_path = project_root / "models" / "crack_detector_v8m4" / "weights" / "best.pt"
   
   # To:
   model_path = project_root / "models" / "crack_detector_v8" / "weights" / "best.pt"
   ```

3. **Test your model**:
   ```bash
   python model_test.py
   ```

4. **Run the app**:
   ```bash
   streamlit run streamlit_app.py
   ```

---

## 🧪 Evaluating Model Performance

To test how well your trained model performs:

```bash
python model_test.py
```

**Metrics explained:**
- **Precision**: Of all detected cracks, what % were real cracks? (Higher is better)
- **Recall**: Of all real cracks, what % did we detect? (Higher is better)
- **mAP50**: Average precision at 50% overlap threshold (0.0-1.0, higher is better)
- **mAP50-95**: Average precision across multiple thresholds (most strict metric)

**Example output:**
```
                 Class     Images  Instances      P      R  mAP50  mAP50-95
                   all        101        150  0.891  0.856  0.924     0.687
                 crack        101        150  0.891  0.856  0.924     0.687
```

**What's good performance?**
- mAP50 > 0.80 = Good
- mAP50 > 0.90 = Excellent
- mAP50 > 0.95 = Outstanding

---

## 🔧 Troubleshooting Common Issues

### Issue 1: Out of Memory During Training

**Error:** `CUDA out of memory` or `RuntimeError: [Errno 12] Cannot allocate memory`

**Solutions:**
```python
# In model_train.py, reduce batch size:
batch=8  # Try 8, 4, or even 2
```

### Issue 2: Training is Very Slow

**Problem:** CPU training takes forever

**Solutions:**
- Use a GPU (NVIDIA with CUDA support)
- Reduce epochs to 50 for testing
- Use smaller model: `yolov8n.pt` instead of `yolov8m.pt`

### Issue 3: Model Not Found Error

**Error:** `Model not found at models/.../best.pt`

**Solutions:**
1. Check if training completed successfully
2. Verify the path in `streamlit_app.py` line 17
3. Make sure `best.pt` exists in the weights folder

### Issue 4: Poor Detection Accuracy

**Problem:** Model misses cracks or gives false positives

**Solutions:**
- Add more training images (aim for 1,000+)
- Improve label quality (accurate bounding boxes)
- Increase epochs to 200
- Use larger model: `yolov8m.pt` or `yolov8l.pt`
- Add more diverse images (different angles, lighting)

### Issue 5: Virtual Environment Activation Fails

**Windows error:** `cannot be loaded because running scripts is disabled`

**Solution:**
```bash
# Run PowerShell as Administrator, then:
Set-ExecutionPolicy RemoteSigned -Scope CurrentUser
```

---

## 📊 Model Performance Tips

### For Better Accuracy:
1. **More Data** - 1,000+ images beats 500 images with better parameters
2. **Quality Labels** - Accurate bounding boxes are crucial
3. **Diverse Dataset** - Include various crack types, sizes, backgrounds
4. **Balanced Classes** - Equal number of crack and non-crack images
5. **Image Quality** - Higher resolution images (avoid blurry photos)

### Training Strategies:
- Start with 50 epochs to test setup
- If results are good, train for 200+ epochs
- Use `patience=50` to auto-stop if not improving
- Monitor `results.png` to see if model is learning

### Deployment Optimization:
- Use `yolov8n.pt` for fastest inference (mobile apps)
- Use `yolov8m.pt` for balanced speed/accuracy (web apps)
- Use `yolov8l.pt` for maximum accuracy (research/analysis)

---

## 🎓 Understanding YOLO Format Labels

Each `.txt` label file contains one line per object:

```
<class_id> <x_center> <y_center> <width> <height>
```

**Example:** `0 0.5 0.3 0.2 0.1`
- `0` = class ID (0=crack, 1=non-cracked)
- `0.5` = center X at 50% of image width
- `0.3` = center Y at 30% of image height  
- `0.2` = box width is 20% of image width
- `0.1` = box height is 10% of image height

**All values are normalized (0.0 to 1.0)!**

---

## 💡 Tips for New Users

### First Time Using?
1. Start with the **pre-trained model** - just run the app!
2. Test with sample images to see how it works
3. Only train your own model if you need custom dataset

### Learning Path:
1. ✅ **Week 1**: Install and run the app with existing model
2. ✅ **Week 2**: Collect and label 100 images for practice
3. ✅ **Week 3**: Train a small model (50 epochs) to understand the process
4. ✅ **Week 4**: Build full dataset (1,000+ images) and train production model

### Resources:
- [YOLOv8 Official Docs](https://docs.ultralytics.com/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [LabelImg Tutorial](https://github.com/tzutalin/labelImg/blob/master/README.rst)

---

## 📈 Hardware Requirements

### Minimum (CPU Training):
- **CPU**: Intel i5 / AMD Ryzen 5 or better
- **RAM**: 16GB
- **Storage**: 10GB free space
- **Training time**: 12-24 hours for 100 epochs

### Recommended (GPU Training):
- **CPU**: Intel i7 / AMD Ryzen 7
- **GPU**: NVIDIA RTX 3060 (8GB VRAM) or better
- **RAM**: 16GB+
- **Storage**: 20GB free space
- **Training time**: 2-4 hours for 100 epochs

### Cloud Alternatives:
- **Google Colab** - Free GPU (limited hours)
- **Kaggle** - Free GPU (30h/week)
- **AWS/Azure** - Paid GPU instances

---

## 📜 License
MIT License - Free to use for personal and commercial projects

## 👨‍💻 Author
Karthik Kumar  
GitHub: [@karthik-kumarux](https://github.com/karthik-kumarux)

## 🤝 Contributing
Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 🆘 Need Help?

If you encounter issues not covered in troubleshooting:
1. Check the [Issues](https://github.com/karthik-kumarux/crack-detection/issues) page
2. Open a new issue with:
   - Error message
   - Your operating system
   - Python version (`python --version`)
   - Steps to reproduce

**Happy Crack Detecting! 🔍🏗️**