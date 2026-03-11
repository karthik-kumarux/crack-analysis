import os
from pathlib import Path
from ultralytics import YOLO

def main():
    # Get the project root directory
    project_root = Path(__file__).parent.absolute()
    
    # Configure paths
    model_path = project_root / "models" / "crack_detector_v8m4" / "weights" / "best.pt"
    data_yaml = project_root / "yolov8_latest" / "data.yaml"
    
    # Check if model exists
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("Please train the model first using model_train.py")
        return
    
    print(f"Loading model from: {model_path}")
    model = YOLO(str(model_path))
    
    # Run evaluation on the validation or test set
    print("\nRunning evaluation...")
    metrics = model.val(
        data=str(data_yaml),
        split='val',          # or 'test' if you have a separate test set
        imgsz=640,
        conf=0.25,
        verbose=True
    )
    
    # Print the performance metrics
    print("\n" + "="*50)
    print("EVALUATION METRICS")
    print("="*50)
    print(f"Precision:    {metrics.box.map:.4f}")
    print(f"Recall:       {metrics.box.map50:.4f}")
    print(f"mAP50:        {metrics.box.map50:.4f}")
    print(f"mAP50-95:     {metrics.box.map:.4f}")
    print("="*50)

if __name__ == "__main__":
    main()
