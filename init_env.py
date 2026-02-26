import os
import sys

def check_cuda():
    print("[*] Checking for CUDA availability...")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"    [+] CUDA is available! Device: {torch.cuda.get_device_name(0)}")
        else:
            print("    [-] CUDA is not available. Using CPU.")
    except ImportError:
        print("    [!] PyTorch is not installed. Will be installed by ultralytics.")

def check_cameras(data_dir="data/raw"):
    print(f"[*] Verifying camera streams in {data_dir}...")
    if not os.path.exists(data_dir):
        print(f"    [!] Directory {data_dir} does not exist.")
        return False

    files = os.listdir(data_dir)
    videos = [f for f in files if f.endswith(('.mp4', '.mov', '.avi'))]
    
    if len(videos) >= 5:
        print(f"    [+] Found {len(videos)} camera streams.")
        return True
    else:
        print(f"    [-] Found {len(videos)} streams. Expected at least 5 camera streams.")
        return False

if __name__ == "__main__":
    print("-" * 40)
    print("Initializing Multi-Camera Soccer Analytics Environment")
    print("-" * 40)
    
    # Check dependencies
    try:
        import ultralytics
        import supervision
        import cv2
        print("[+] Core dependencies verified.")
    except ImportError as e:
        print(f"[-] Dependency issue: {e}")
        print("    Please run: pip install -r requirements.txt")
        sys.exit(1)

    check_cuda()
    check_cameras(os.path.join(os.path.dirname(__file__), "data", "raw"))
    print("-" * 40)
    print("Actual Next Step: Place the 5 camera recorded videos into the 'data/raw' folder for ingestion.")
    print("-" * 40)
