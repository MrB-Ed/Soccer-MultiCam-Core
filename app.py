import gradio as gr
import cv2
import tempfile
import os
from ultralytics import YOLO

# Pre-load the YOLOv11 nano model
try:
    model = YOLO("models/yolo11n.pt")
except Exception as e:
    print(f"Failed to load YOLO model: {e}")
    model = None

def process_video(video_path, conf_threshold):
    if not video_path or model is None:
        return None
        
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
        
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Create a temporary output file (Gradio handles cleanup)
    temp_dir = tempfile.gettempdir()
    out_path = os.path.join(temp_dir, "output_tracked.mp4")
    
    # We use mp4v codec for standard mp4
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Run inference
        results = model(frame, conf=conf_threshold, verbose=False)
        
        # Draw boxes
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                class_id = int(box.cls[0])
                conf = float(box.conf[0])
                class_name = model.names[class_id]
                
                if class_name in ['person', 'sports ball']:
                    color = (0, 255, 0) if class_name == 'person' else (0, 165, 255)
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    cv2.putText(frame, f"{class_name} {conf:.2f}", (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
        out.write(frame)
        
    cap.release()
    out.release()
    
    return out_path

# Create the Gradio interface
with gr.Blocks(title="MultiCam Soccer Analytics: Easy UI", theme=gr.themes.Base()) as demo:
    gr.Markdown("# ⚽ MultiCam Soccer Analytics")
    gr.Markdown("Easily drag and drop your camera feed to test tracking without any code.")
    
    with gr.Row():
        with gr.Column():
            video_input = gr.Video(label="Input Video Feed")
            conf_slider = gr.Slider(minimum=0.1, maximum=1.0, value=0.25, step=0.05, label="Detection Confidence Threshold")
            process_btn = gr.Button("Process Video Tracker", variant="primary")
            
        with gr.Column():
            video_output = gr.Video(label="Output Tracking Video")
            
    # Connect functionality
    process_btn.click(fn=process_video, inputs=[video_input, conf_slider], outputs=video_output)

if __name__ == "__main__":
    print("[*] Starting Web UI for Computer Vision...")
    print("[*] You can access the interface in your browser once loaded below!")
    demo.launch(server_name="127.0.0.1", server_port=7860, show_error=True, inbrowser=True)
