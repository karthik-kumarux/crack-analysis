import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
import os
from pathlib import Path

# Page config
st.set_page_config(page_title="Crack Detection Analysis", layout="wide")

@st.cache_resource
def load_model():
    """Load the YOLO model"""
    # Use Path for system-independent path handling
    project_root = Path(__file__).parent.absolute()
    model_path = project_root / "models" / "crack_detector_v8m4" / "weights" / "best.pt"
    
    try:
        if not model_path.exists():
            st.error(f"Model not found at {model_path}. Please train the model first.")
            return None
        model = YOLO(str(model_path))
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

def calculate_crack_dimensions(box_coords, image_shape, pixels_per_mm=1.0):
    """Calculate crack width and height in pixels and mm"""
    x1, y1, x2, y2 = box_coords
    width_px = abs(x2 - x1)
    height_px = abs(y2 - y1)
    
    # Convert to mm
    width_mm = width_px / pixels_per_mm
    height_mm = height_px / pixels_per_mm
    
    return width_px, height_px, width_mm, height_mm

def detect_reference_scale(image, reference_size_mm):
    """Detect circular reference objects (coins) for scale calibration"""
    img_gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    
    # Use HoughCircles to detect circular objects
    circles = cv2.HoughCircles(
        img_gray, cv2.HOUGH_GRADIENT, 1, 20,
        param1=50, param2=30, minRadius=10, maxRadius=200
    )
    
    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")
        # Use the largest circle as reference
        largest_circle = max(circles, key=lambda c: c[2])
        diameter_pixels = largest_circle[2] * 2
        pixels_per_mm = diameter_pixels / reference_size_mm
        return pixels_per_mm, largest_circle
    
    return None, None

def detect_and_analyze(image, model, pixels_per_mm=1.0):
    """Detect cracks and analyze dimensions"""
    # Convert PIL to numpy array directly
    img_array = np.array(image)
    
    # Run inference directly on the numpy array
    results = model(img_array)
    result = results[0]
    
    # Convert to OpenCV format for drawing
    img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    detections = []
    
    if result.boxes is not None and len(result.boxes) > 0:
        for i, box in enumerate(result.boxes):
            # Get coordinates and confidence
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            confidence = box.conf[0].cpu().numpy()
            
            # Calculate dimensions
            width_px, height_px, width_mm, height_mm = calculate_crack_dimensions(
                [x1, y1, x2, y2], img_array.shape, pixels_per_mm
            )
            
            # Draw bounding box
            cv2.rectangle(img_cv, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            
            # Add labels with mm measurements
            label = f'Crack {i+1}: {confidence:.2f} ({width_mm:.1f}x{height_mm:.1f}mm)'
            cv2.putText(img_cv, label, (int(x1), int(y1-10)), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
            detections.append({
                'crack_id': i + 1,
                'confidence': float(confidence),
                'width_pixels': float(width_px),
                'height_pixels': float(height_px),
                'width_mm': float(width_mm),
                'height_mm': float(height_mm),
                'area_pixels': float(width_px * height_px),
                'area_mm2': float(width_mm * height_mm),
                'coordinates': [float(x1), float(y1), float(x2), float(y2)]
            })
    
    # Convert back to RGB for display
    result_img = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    
    return result_img, detections

def main():
    st.title("🔍 Crack Detection & Analysis")
    st.markdown("Upload an image to detect cracks and analyze their dimensions")
    
    # Load model
    model = load_model()
    if model is None:
        st.error("Failed to load the model. Please check the model path.")
        return
    
    # Scale calibration section
    st.subheader("📏 Scale Calibration")
    
    scale_method = st.radio(
        "Choose calibration method:",
        ["Manual Scale Input", "Reference Object (Coin/Ruler)", "No Calibration (pixels only)"]
    )
    
    pixels_per_mm = 1.0
    
    if scale_method == "Manual Scale Input":
        col_scale1, col_scale2 = st.columns(2)
        with col_scale1:
            known_distance_mm = st.number_input("Known distance (mm)", value=10.0, min_value=0.1)
        with col_scale2:
            known_distance_pixels = st.number_input("Distance in pixels", value=100.0, min_value=1.0)
        pixels_per_mm = known_distance_pixels / known_distance_mm
        st.info(f"Scale: {pixels_per_mm:.2f} pixels per mm")
    
    elif scale_method == "Reference Object (Coin/Ruler)":
        reference_objects = {
            "1 Euro Coin": 23.25,
            "US Quarter": 24.26,
            "US Penny": 19.05,
            "UK 1 Pound Coin": 23.0,
            "Custom Size": 0
        }
        
        selected_ref = st.selectbox("Select reference object:", list(reference_objects.keys()))
        
        if selected_ref == "Custom Size":
            reference_size = st.number_input("Reference object diameter (mm)", value=20.0, min_value=0.1)
        else:
            reference_size = reference_objects[selected_ref]
            st.info(f"Using {selected_ref}: {reference_size} mm diameter")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an image file", 
        type=['png', 'jpg', 'jpeg', 'bmp'],
        help="Upload an image to detect cracks"
    )
    
    if uploaded_file is not None:
        # Display original image
        image = Image.open(uploaded_file)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Image")
            st.image(image, use_column_width=True)
        
        # Auto-detect reference scale if selected
        if scale_method == "Reference Object (Coin/Ruler)":
            with st.spinner("Detecting reference scale..."):
                detected_scale, circle = detect_reference_scale(image, reference_size)
                if detected_scale:
                    pixels_per_mm = detected_scale
                    st.success(f"✅ Reference detected! Scale: {pixels_per_mm:.2f} pixels/mm")
                else:
                    st.warning("⚠️ No reference object detected. Using manual input or pixel measurements.")
                    if scale_method == "Reference Object (Coin/Ruler)":
                        pixels_per_mm = st.number_input("Manual pixels per mm:", value=10.0, min_value=0.1)
        
        # Process image
        with st.spinner("Analyzing image for cracks..."):
            result_img, detections = detect_and_analyze(image, model, pixels_per_mm)
        
        with col2:
            st.subheader("Detection Results")
            st.image(result_img, use_column_width=True)
        
        # Analysis results
        st.subheader("📊 Analysis Results")
        
        if detections:
            st.success(f"Found {len(detections)} crack(s)")
            
            # Create metrics columns
            metrics_cols = st.columns(4)
            with metrics_cols[0]:
                st.metric("Total Cracks", len(detections))
            with metrics_cols[1]:
                avg_confidence = np.mean([d['confidence'] for d in detections])
                st.metric("Avg Confidence", f"{avg_confidence:.2f}")
            with metrics_cols[2]:
                if pixels_per_mm > 1:
                    total_area_mm = sum([d['area_mm2'] for d in detections])
                    st.metric("Total Area", f"{total_area_mm:.1f} mm²")
                else:
                    total_area = sum([d['area_pixels'] for d in detections])
                    st.metric("Total Area", f"{total_area:.0f} px²")
            with metrics_cols[3]:
                if pixels_per_mm > 1:
                    max_width_mm = max([d['width_mm'] for d in detections])
                    st.metric("Max Width", f"{max_width_mm:.1f} mm")
                else:
                    max_width = max([d['width_pixels'] for d in detections])
                    st.metric("Max Width", f"{max_width:.0f} px")
            
            # Detailed results table
            st.subheader("📋 Detailed Measurements")
            
            for detection in detections:
                with st.expander(f"Crack {detection['crack_id']} - Confidence: {detection['confidence']:.2f}"):
                    col_a, col_b, col_c = st.columns(3)
                    
                    with col_a:
                        st.metric("Width (px)", f"{detection['width_pixels']:.1f}")
                        st.metric("Height (px)", f"{detection['height_pixels']:.1f}")
                        if pixels_per_mm > 1:
                            st.metric("Width (mm)", f"{detection['width_mm']:.2f}")
                            st.metric("Height (mm)", f"{detection['height_mm']:.2f}")
                    
                    with col_b:
                        st.metric("Area (px²)", f"{detection['area_pixels']:.1f}")
                        if pixels_per_mm > 1:
                            st.metric("Area (mm²)", f"{detection['area_mm2']:.2f}")
                        st.metric("Confidence", f"{detection['confidence']:.3f}")
                    
                    with col_c:
                        st.write("**Coordinates:**")
                        x1, y1, x2, y2 = detection['coordinates']
                        st.write(f"Top-left: ({x1:.0f}, {y1:.0f})")
                        st.write(f"Bottom-right: ({x2:.0f}, {y2:.0f})")
            
            # Download results
            if st.button("📥 Download Analysis Report"):
                report = f"Crack Detection Analysis Report\n"
                report += f"================================\n"
                report += f"Scale: {pixels_per_mm:.2f} pixels per mm\n"
                report += f"Total cracks detected: {len(detections)}\n"
                report += f"Average confidence: {avg_confidence:.3f}\n\n"
                
                for i, detection in enumerate(detections, 1):
                    report += f"Crack {i}:\n"
                    report += f"  - Confidence: {detection['confidence']:.3f}\n"
                    report += f"  - Width: {detection['width_pixels']:.1f} pixels"
                    if pixels_per_mm > 1:
                        report += f" ({detection['width_mm']:.2f} mm)"
                    report += f"\n  - Height: {detection['height_pixels']:.1f} pixels"
                    if pixels_per_mm > 1:
                        report += f" ({detection['height_mm']:.2f} mm)"
                    report += f"\n  - Area: {detection['area_pixels']:.1f} px²"
                    if pixels_per_mm > 1:
                        report += f" ({detection['area_mm2']:.2f} mm²)"
                    report += f"\n\n"
                
                st.download_button(
                    label="Download Report",
                    data=report,
                    file_name="crack_analysis_report.txt",
                    mime="text/plain"
                )
        else:
            st.info("No cracks detected in the image")
    
    else:
        st.info("👆 Please upload an image to start the analysis")

if __name__ == "__main__":
    main()