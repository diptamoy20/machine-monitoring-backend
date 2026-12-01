import os
import json
import time
import logging
import threading
from datetime import datetime

try:
    from ml_core.camera_config import CAMERAS_CONFIG_JSON, SERVER_LOG_PATH, get_camera_url
except ImportError:
    from camera_config import CAMERAS_CONFIG_JSON, SERVER_LOG_PATH, get_camera_url

CONFIG_PATH = CAMERAS_CONFIG_JSON

# Custom Formatter for server.log
formatter = logging.Formatter('%(asctime)s [CAMERA_LOG] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')

server_logger = logging.getLogger("camera_health_logger")
server_logger.setLevel(logging.INFO)

# Attach single FileHandler for Project Root server.log
try:
    file_handler = logging.FileHandler(SERVER_LOG_PATH, mode='a', encoding='utf-8')
    file_handler.setFormatter(formatter)
    server_logger.addHandler(file_handler)
except Exception as e:
    print(f"Error attaching FileHandler for {SERVER_LOG_PATH}: {e}")

# Console handler
console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)
server_logger.addHandler(console_handler)


def format_duration(seconds):
    sec = int(max(0, seconds))
    hours = sec // 3600
    minutes = (sec % 3600) // 60
    secs = sec % 60
    return f"{hours}h {minutes:02d}m {secs:02d}s"


STATE_FILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "camera_health_state.json")

class CameraHealthLogger:
    def __init__(self, config_path=CONFIG_PATH, state_path=STATE_FILE_PATH):
        self.config_path = config_path
        self.state_path = state_path
        self.lock = threading.Lock()
        self.cameras = {}
        self.last_periodic_report = time.time()
        self._load_config()

    def _load_config(self):
        if not os.path.exists(self.config_path):
            server_logger.warning(f"Config file {self.config_path} not found.")
            return

        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            cams = data.get("cameras", [])
            now = time.time()
            for c in cams:
                cid = c.get("camera_id")
                if cid:
                    self.cameras[cid] = {
                        "camera_name": c.get("camera_name", cid),
                        "rtsp_url": c.get("rtsp_url", ""),
                        "channel": c.get("channel", 0),
                        "machines": c.get("machines", []),
                        "status": "INITIALIZING",
                        "last_status_change": now,
                        "online_total_sec": 0.0,
                        "offline_total_sec": 0.0,
                        "reconnect_count": 0,
                    }

            # Merge existing state from disk if present
            self._reload_state_from_disk()

            server_logger.info(f"Loaded {len(self.cameras)} camera configuration(s) from {self.config_path}")
        except Exception as e:
            server_logger.error(f"Error loading {self.config_path}: {e}")

    def _reload_state_from_disk(self):
        if os.path.exists(self.state_path):
            try:
                with open(self.state_path, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                for cid, state in saved.items():
                    if cid in self.cameras:
                        self.cameras[cid].update(state)
                    else:
                        self.cameras[cid] = state
            except Exception as e:
                pass

    def _save_state_to_disk(self):
        try:
            temp_file = self.state_path + ".tmp"
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(self.cameras, f, indent=2)
            os.replace(temp_file, self.state_path)
        except Exception as e:
            pass

    def get_camera_config(self, camera_id_or_channel):
        """Finds camera configuration dict by camera_id, channel number, or camera name."""
        with self.lock:
            self._reload_state_from_disk()
            if camera_id_or_channel in self.cameras:
                return self.cameras[camera_id_or_channel]
            
            for cid, cinfo in self.cameras.items():
                if str(cinfo.get("channel")) == str(camera_id_or_channel):
                    return cinfo
                if camera_id_or_channel.lower() in cid.lower() or camera_id_or_channel.lower() in cinfo.get("camera_name", "").lower():
                    return cinfo
        return None

    def update_camera_status(self, camera_id, is_online, rtsp_url="", details=""):
        now = time.time()
        with self.lock:
            self._reload_state_from_disk()

            if camera_id not in self.cameras:
                self.cameras[camera_id] = {
                    "camera_name": camera_id,
                    "rtsp_url": rtsp_url,
                    "status": "INITIALIZING",
                    "last_status_change": now,
                    "online_total_sec": 0.0,
                    "offline_total_sec": 0.0,
                    "reconnect_count": 0,
                }

            cam = self.cameras[camera_id]
            prev_status = cam["status"]
            new_status = "ONLINE" if is_online else "OFFLINE"

            if rtsp_url:
                cam["rtsp_url"] = rtsp_url

            if prev_status != new_status:
                elapsed = now - cam["last_status_change"]
                duration_str = format_duration(elapsed)

                if prev_status == "ONLINE":
                    cam["online_total_sec"] += elapsed
                elif prev_status == "OFFLINE":
                    cam["offline_total_sec"] += elapsed

                cam["status"] = new_status
                cam["last_status_change"] = now

                if new_status == "ONLINE":
                    prev_msg = f"Previous OFFLINE Duration: {duration_str}" if prev_status == "OFFLINE" else "Initial Connection"
                    server_logger.info(f"[ONLINE] {camera_id} ({cam.get('camera_name', camera_id)}) came ONLINE | {prev_msg} | RTSP: {cam['rtsp_url']}")
                else:
                    cam["reconnect_count"] += 1
                    prev_msg = f"Previous ONLINE Duration: {duration_str}" if prev_status == "ONLINE" else "Connection Failed"
                    reason_msg = f" | Details: {details}" if details else ""
                    server_logger.warning(f"[OFFLINE] {camera_id} ({cam.get('camera_name', camera_id)}) went OFFLINE | {prev_msg}{reason_msg} | RTSP: {cam['rtsp_url']}")

                # Persist updated status immediately to disk for multi-process sharing
                self._save_state_to_disk()
            else:
                # Still save state periodically so timestamps & heartbeats stay fresh
                self._save_state_to_disk()

    def log_periodic_summary(self, interval_sec=60):
        """Periodically writes camera uptime/downtime status report to server.log."""
        now = time.time()
        with self.lock:
            if now - self.last_periodic_report < interval_sec:
                return
            self.last_periodic_report = now
            self._reload_state_from_disk()

            reports = []
            for cid, cam in self.cameras.items():
                curr_elapsed = now - cam["last_status_change"]
                dur_str = format_duration(curr_elapsed)
                st = cam["status"]
                reports.append(f"{cid}: {st} (Current State Duration: {dur_str})")

            summary_str = " | ".join(reports)
            server_logger.info(f"[STATUS_REPORT] {summary_str}")

    def get_all_camera_status(self):
        now = time.time()
        result = {}
        with self.lock:
            self._reload_state_from_disk()

            for cid, cam in self.cameras.items():
                curr_duration = now - cam.get("last_status_change", now)
                result[cid] = {
                    "camera_id": cid,
                    "camera_name": cam.get("camera_name", cid),
                    "channel": cam.get("channel"),
                    "rtsp_url": cam.get("rtsp_url"),
                    "status": cam.get("status", "INITIALIZING"),
                    "current_state_duration_seconds": round(curr_duration, 1),
                    "current_state_duration_formatted": format_duration(curr_duration),
                    "reconnect_count": cam.get("reconnect_count", 0),
                    "machines": cam.get("machines", [])
                }
        return result


# Singleton instance for easy application use
camera_health_logger = CameraHealthLogger()
