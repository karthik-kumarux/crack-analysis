import os
from pathlib import Path
from ultralytics import YOLO
import torch

def main():
    # Get the project root directory (where this script is located)
    project_root = Path(__file__).parent.absolute()
    
    # Configure paths relative to project root
    data_yaml = project_root / "yolov8_latest" / "data.yaml"
    
    # Auto-detect device (GPU if available, otherwise CPU)
    device = 0 if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Initialize model (yolov8n.pt for faster training, yolov8m.pt for better accuracy)
    model = YOLO("yolov8n.pt")  # Change to yolov8m.pt for better accuracy
    
    # Training configuration
    model.train(
        data=str(data_yaml),
        epochs=100,              # Adjust based on your needs
        imgsz=640,               # Image size
        batch=16,                # Reduce if memory issues (try 8 or 4)
        device=device,           # Auto-detected GPU/CPU
        name="crack_detector_v8",
        patience=50,             # Early stopping patience
        save=True,               # Save checkpoints
        plots=True,              # Generate training plots
        project=str(project_root / "models")  # Clean single folder for all models
    )
    
    print("\nTraining completed!")
    print(f"Best model saved at: {project_root}/models/crack_detector_v8/weights/best.pt")

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()  # Required for Windows
    main()
