# app.py
import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os
from detector import VehicleDetector
from utils import classify_traffic

st.set_page_config(page_title="Traffic Congestion Detection", layout="wide")

@st.cache_resource
def load_model():
    return VehicleDetector()

def process_image(image, detector):
    result_image, vehicle_count = detector.detect_image(image)
    congestion_level = classify_traffic(vehicle_count)
    return result_image, vehicle_count, congestion_level

def process_video(video_path, detector, progress_bar):
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    out = cv2.VideoWriter(temp_file.name, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    
    frame_count = 0
    vehicle_counts = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        result_frame, vehicle_count = detector.detect_image(frame)
        vehicle_counts.append(vehicle_count)
        out.write(result_frame)
        
        frame_count += 1
        progress_bar.progress(frame_count / total_frames)
    
    cap.release()
    out.release()
    
    avg_vehicle_count = int(np.mean(vehicle_counts)) if vehicle_counts else 0
    congestion_level = classify_traffic(avg_vehicle_count)
    
    return temp_file.name, avg_vehicle_count, congestion_level

def main():
    st.title("🚦 Traffic Congestion Detection Tool")
    st.markdown("Upload an image or video to detect traffic congestion levels")
    
    detector = load_model()
    
    input_type = st.radio("Select input type:", ["Image", "Video"])
    
    uploaded_file = st.file_uploader(
        f"Upload {input_type.lower()}",
        type=["jpg", "jpeg", "png", "mp4"] if input_type == "Video" else ["jpg", "jpeg", "png"]
    )
    
    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        
        if input_type == "Image":
            image = Image.open(uploaded_file)
            image_np = np.array(image)
            
            with st.spinner("Processing image..."):
                result_image, vehicle_count, congestion_level = process_image(image_np, detector)
            
            with col1:
                st.subheader("Original Image")
                st.image(image, use_container_width=True)
            
            with col2:
                st.subheader("Processed Image")
                st.image(result_image, use_container_width=True)
            
            st.markdown("---")
            st.markdown(f"### 📊 Results")
            st.markdown(f"**Vehicle Count:** {vehicle_count}")
            st.markdown(f"**Congestion Level:** {congestion_level}")
            
            if congestion_level == "Low Traffic":
                st.success(f"🚗 {congestion_level}")
            elif congestion_level == "Medium Traffic":
                st.warning(f"🚙 {congestion_level}")
            else:
                st.error(f"🚛 {congestion_level}")
        
        else:
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded_file.read())
            video_path = tfile.name
            
            progress_bar = st.progress(0)
            
            with st.spinner("Processing video..."):
                result_video_path, avg_vehicle_count, congestion_level = process_video(
                    video_path, detector, progress_bar
                )
            
            progress_bar.progress(1.0)
            
            st.video(result_video_path)
            
            st.markdown("---")
            st.markdown(f"### 📊 Results")
            st.markdown(f"**Average Vehicle Count:** {avg_vehicle_count}")
            st.markdown(f"**Congestion Level:** {congestion_level}")
            
            if congestion_level == "Low Traffic":
                st.success(f"🚗 {congestion_level}")
            elif congestion_level == "Medium Traffic":
                st.warning(f"🚙 {congestion_level}")
            else:
                st.error(f"🚛 {congestion_level}")
            
            os.unlink(video_path)
            os.unlink(result_video_path)

if __name__ == "__main__":
    main()