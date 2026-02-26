import cv2
from ultralytics import YOLO
import sys

def main(video_path):
    print(f"Loading sample video: {video_path}")
    # YOLO11 default weights. Will download if not present in models/
    model = YOLO("models/yolo11n.pt") 
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video at {video_path}.")
        return
        
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        results = model(frame, verbose=False)
        frame_count += 1
        
        # Output player/ball coordinates
        print(f"--- Frame {frame_count} ---")
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Get coordinates
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                class_id = int(box.cls[0])
                conf = float(box.conf[0])
                
                class_name = model.names[class_id]
                
                # In COCO (default YOLO weights), person is 0, sports ball is 32
                if class_name in ['person', 'sports ball']:
                    print(f"Detected {class_name} at [{x1:.2f}, {y1:.2f}, {x2:.2f}, {y2:.2f}] (Conf: {conf:.2f})")
                    
                    color = (0, 255, 0) if class_name == 'person' else (0, 165, 255)
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    cv2.putText(frame, f"{class_name}", (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Skip display in CI/automation unless run manually with UI
        # cv2.imshow("Tracking Baseline", frame)
        # if cv2.waitKey(1) & 0xFF == ord('q'):
        #     break

    cap.release()
    cv2.destroyAllWindows()
    print("Inference completed.")

if __name__ == "__main__":
    print("Baseline Inference Template (track_v1.py)")
    if len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        print("Usage: python src/track_v1.py <video_path>")
        print("Example: python src/track_v1.py data/raw/cam1.mp4")
