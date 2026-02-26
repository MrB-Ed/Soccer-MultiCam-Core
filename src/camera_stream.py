import os
import cv2
import torch
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class CameraStream:
    """
    Object-Oriented representation of a camera feed.
    Handles dynamic discovery, hardware acceleration, and metadata extraction.
    """
    def __init__(self, video_path_relative):
        """
        Initializes a CameraStream using explicit relative pathing.
        """
        # Resolve to absolute internally, but initialization takes a relative path from the project root
        self.project_root = Path(__file__).resolve().parent.parent
        self.video_path = self.project_root / video_path_relative
        
        self.metadata = {}
        self.device = self._get_device()
        self.cap = None
        
        if self.video_path.exists():
            self._probe_metadata()
        else:
            print(f"[!] Warning: Data source '{self.video_path}' not found upon initialization.")

    def _get_device(self):
        """
        Defaults to NVIDIA CUDA if available, falling back to CPU.
        Returns the appropriate device string for tracking models.
        """
        forced_device = os.getenv("FORCE_DEVICE", "").lower()
        if forced_device in ["cuda", "cpu"]:
            return forced_device
            
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _probe_metadata(self):
        """
        Extracts source agnostic metadata (resolution, fps, frame count).
        """
        cap = cv2.VideoCapture(str(self.video_path))
        if cap.isOpened():
            self.metadata['fps'] = cap.get(cv2.CAP_PROP_FPS)
            self.metadata['width'] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.metadata['height'] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.metadata['total_frames'] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.metadata['codec'] = cap.get(cv2.CAP_PROP_FOURCC)
            cap.release()
        else:
            print(f"[!] Failed to open the video file {self.video_path} to read metadata.")

    def open_stream(self):
        """Opens the video capture stream."""
        self.cap = cv2.VideoCapture(str(self.video_path))
        return self.cap.isOpened()

    def close_stream(self):
        """Closes the video capture stream."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def read_frame(self):
        """Reads the next frame from the stream."""
        if self.cap is None or not self.cap.isOpened():
            return False, None
        return self.cap.read()

    def get_summary(self):
        """Returns a string summary of the stream."""
        return (f"CameraStream(Path: {self.video_path.name}, "
                f"Res: {self.metadata.get('width')}x{self.metadata.get('height')}, "
                f"FPS: {self.metadata.get('fps')}, "
                f"Hardware: {self.device})")

    @classmethod
    def discover_streams(cls, data_dir_relative="data/raw"):
        """
        Dynamically scans a directory for video files and returns a list of CameraStream objects.
        Drop-and-detect functionality.
        """
        project_root = Path(__file__).resolve().parent.parent
        data_dir = project_root / data_dir_relative
        
        if not data_dir.exists():
            print(f"[!] Directory '{data_dir}' does not exist.")
            return []
            
        streams = []
        for file in os.listdir(data_dir):
            if file.endswith(('.mp4', '.mov', '.avi', '.mkv')):
                # Create an instance with the relative path
                relative_path = Path(data_dir_relative) / file
                streams.append(cls(str(relative_path)))
                
        return streams
