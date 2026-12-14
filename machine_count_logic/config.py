import os

# MC-001 config file for counting product and machine status as well.
"""Tuneable configuration for machine_counting.py."""

# Model & Video Source
# Set VIDEO_SOURCE to an "rtsp://..." URL (uses RtspStreamReader) or a video path / camera index (uses cv2.VideoCapture)
MODEL_PATH = r"D:\machine-monitoring-opencv_lean_06-11-2026\machine_count_logic\2nd_yoloseg_11.pt"
# VIDEO_SOURCE = r"D:\opencv\rtsp_reader_sourav_MC-001\rtsp_reader_sourav_MC-001\factory_dataset.mp4"
CONF_THRESHOLD = 0.80
# CONF_THRESHOLD = 0.889
VIDEO_SOURCE = r"rtsp://admin:admin@123@103.57.247.234:554/cam/realmonitor?channel=24&subtype=1"


# RTSP Reader Settings (used automatically when VIDEO_SOURCE starts with "rtsp://")
RTSP_FRAME_TIMEOUT = 5.0
RTSP_USE_GSTREAMER = True

# Frame Size (set either to None to keep original video resolution)
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Stroke Counting Parameters
COUNT_ON = "down"          # "down" or "up"
HYSTERESIS = 5.0           # Vertical hysteresis in pixels
SMOOTH_ALPHA = 0.45        # EMA smoothing factor (0.0 < alpha <= 1.0)
HISTORY_LEN = 140          # Number of frames shown in the live signal graph
ANCHOR = "center"          # "center", "bottom_left", "bottom_center", "top_center"

# UI & Payload Logging
SHOW_WINDOW = True        # Set True to display OpenCV preview window, False for headless
WINDOW_NAME = "YOLO Custom Detection"
DOT_RADIUS = 6
MACHINE_ID = "MC-001"
PAYLOAD_INTERVAL_SECONDS = 10
PAYLOAD_LOG_FILE = "count_payloads.json"
# BACKEND_API_URL = "http://127.0.0.1:8000/api/counts"
BACKEND_API_URL = None
API_TIMEOUT_SECONDS = 3.0

# ROI & Detection ID Filtering (eliminates false / secondary detections)
USE_ROI_FILTER = True
ROI_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "roi_config.json"
)
ROI_CHANNEL = "channel_24"
ROI_MACHINE_ID = "MC-001"
MIN_TRACK_FRAMES = 5
