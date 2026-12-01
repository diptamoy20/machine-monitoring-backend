"""
Centralized Camera Configuration Module (camera_config.py)
Centralizes all RTSP Camera URLs, channel mappings, model paths, and system settings.
"""
import os
import json

# Base Directories
ML_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(ML_CORE_DIR)

# Central JSON Configuration File Path (in Project Root)
CAMERAS_CONFIG_JSON = os.path.join(BASE_DIR, "cameras_config.json")

# Centralized RTSP Camera URLs
CAMERA_1_URL = os.getenv("RTSP_URL_23", "")
CAMERA_2_URL = os.getenv("RTSP_URL_24", "")
CAMERA_3_URL = os.getenv("RTSP_URL_25", "")

# Legacy / Alternative Alias Names
RTSP_URL_1 = CAMERA_1_URL
RTSP_URL_2 = CAMERA_2_URL
RTSP_URL_3 = CAMERA_3_URL
DEFAULT_RTSP_URL = CAMERA_3_URL

# Central Camera Dictionary Mapping
CAMERA_URLS = {
    "camera1_channel_23": CAMERA_1_URL,
    "camera2_channel_24": CAMERA_2_URL,
    "camera3_channel_25": CAMERA_3_URL,
    "23": CAMERA_1_URL,
    "24": CAMERA_2_URL,
    "25": CAMERA_3_URL,
}

# Shared YOLO Model Path
MODEL_PATH = r"D:\machine-monitoring-opencv_lean_06-11-2026\machine-monitoring-opencv_lean_20261007_164234\machine-monitoring-opencv\best (6).pt"

# Server Log File Path (Project Root)
SERVER_LOG_PATH = os.path.join(BASE_DIR, "server.log")


def load_cameras_config_json():
    """Loads JSON config file if present, returning camera mappings."""
    if os.path.exists(CAMERAS_CONFIG_JSON):
        try:
            with open(CAMERAS_CONFIG_JSON, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[camera_config.py] Warning: Error reading {CAMERAS_CONFIG_JSON}: {e}")
    return {}


def get_camera_url(camera_id_or_channel, default_fallback=None):
    """
    Centralized getter for camera RTSP URL.
    1. Checks cameras_config.json
    2. Checks CAMERA_URLS dictionary
    3. Returns provided default_fallback or CAMERA_1_URL as last resort.
    """
    cfg_data = load_cameras_config_json()
    cams = cfg_data.get("cameras", [])
    str_key = str(camera_id_or_channel).lower()

    for cam in cams:
        cid = str(cam.get("camera_id", "")).lower()
        channel = str(cam.get("channel", ""))
        cname = str(cam.get("camera_name", "")).lower()

        if str_key == cid or str_key == channel or str_key in cname:
            if cam.get("rtsp_url"):
                return cam["rtsp_url"]

    # Fallback to python dictionary
    if str_key in CAMERA_URLS:
        return CAMERA_URLS[str_key]

    for key, url in CAMERA_URLS.items():
        if str_key in key.lower():
            return url

    return default_fallback or CAMERA_1_URL
