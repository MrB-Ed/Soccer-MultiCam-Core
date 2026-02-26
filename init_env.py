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
        print(f"    [!] Directory {data_dir} does not exist. Creating it...")
        os.makedirs(data_dir, exist_ok=True)
        return 0

    files = os.listdir(data_dir)
    videos = [f for f in files if f.endswith(('.mp4', '.mov', '.avi'))]
    
    count = len(videos)
    if count > 0:
        print(f"    [+] Drop-and-Detect: Found {count} camera stream(s) ready for processing.")
    else:
        print("    [-] Drop-and-Detect: No camera streams found in the data directory yet.")
    return count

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
    count = check_cameras(os.path.join(os.path.dirname(__file__), "data", "raw"))
    print("-" * 40)
    if count == 0:
        print("Actual Next Step: Place any number of camera recorded videos into the 'data/raw' folder for ingestion.")
    else:
        print(f"Ready: {count} streams available for processing. Run the app or scripts to begin.")
    print("-" * 40)
