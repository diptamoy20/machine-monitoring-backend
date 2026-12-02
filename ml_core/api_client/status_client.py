import cv2
import base64
import time
import requests
import threading
import queue
import logging
import numpy as np

from ml_core.api_client.config import MACHINE_STATUS_URL

logger = logging.getLogger(__name__)

def crop_machine_snapshot(frame, polygon_points):
    """
    Crops & zooms into a specific machine polygon ROI with +20% margin padding.
    Produces a focused thumbnail centered on that specific machine.
    """
    if frame is None or not polygon_points or len(polygon_points) < 3:
        return frame

    try:
        h, w = frame.shape[:2]
        pts = np.array(polygon_points, dtype=np.int32)
        x, y, roi_w, roi_h = cv2.boundingRect(pts)

        # Add 20% margin padding around machine box for context
        pad_x = int(roi_w * 0.20) + 15
        pad_y = int(roi_h * 0.20) + 15

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + roi_w + pad_x)
        y2 = min(h, y + roi_h + pad_y)

        cropped = frame[y1:y2, x1:x2]
        if cropped.size > 0:
            return cropped
    except Exception as e:
        logger.warning(f"Error cropping ROI snapshot: {e}")
    return frame

class BackendStatusClient:
    def __init__(self, backend_url=MACHINE_STATUS_URL, heartbeat_interval=2.0):
        self.backend_url = backend_url
        self.heartbeat_interval = heartbeat_interval
        self.queue = queue.Queue(maxsize=500)
        self.running = False
        self.thread = None
        self.last_sent_status = {}
        self.last_sent_time = {}
        self.session = requests.Session()

    def start(self):
        if not self.running:
            self.running = True
            self.thread = threading.Thread(target=self._worker, daemon=True)
            self.thread.start()
            logger.info(f"BackendStatusClient worker thread started. Target API: {self.backend_url}")

    def stop(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)

    def send_status_update(self, machine_name, status, displacement_meters=0.0, direction="STATIONARY", camera_name="Camera_1", notes=None, force=False, frame=None, polygon_points=None, video_url=None):
        """
        Enqueues status update. Sends immediately if status changed or if force=True or if heartbeat interval exceeded.
        Captures Base64 JPEG frame snapshot cropped specifically to the machine ROI.
        Optionally includes video_url for 30s event recording clip.
        """
        now = time.time()
        prev_status = self.last_sent_status.get(machine_name)
        last_time = self.last_sent_time.get(machine_name, 0.0)

        # Normalize status string: "active_machine" -> "RUNNING", "inactive_machine" -> "STOPPED"
        norm_status = "RUNNING" if status.lower() in ["running", "active", "active_machine"] else "STOPPED"

        status_changed = (prev_status != norm_status)
        heartbeat_due = (now - last_time >= self.heartbeat_interval)

        if force or status_changed or heartbeat_due or video_url is not None:
            payload = {
                "machine_name": machine_name,
                "camera_name": camera_name,
                "status": norm_status,
                "displacement_meters": round(float(displacement_meters), 2),
                "direction": direction,
                "notes": notes or f"Status: {norm_status} (Displacement: {displacement_meters:.2f}m)"
            }
            if video_url:
                payload["video_url"] = video_url

            # Encode frame snapshot (cropped to machine ROI) as Base64 JPEG on state transition
            if frame is not None and (status_changed or force or machine_name not in self.last_sent_status):
                try:
                    crop_target = crop_machine_snapshot(frame, polygon_points)
                    h, w = crop_target.shape[:2]
                    thumb_w = 640
                    thumb_h = max(180, int(h * (thumb_w / max(1, w))))
                    resized = cv2.resize(crop_target, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
                    _, buffer = cv2.imencode('.jpg', resized, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    payload["image_base64"] = base64.b64encode(buffer).decode('utf-8')
                except Exception as e:
                    logger.warning(f"Error encoding frame for {machine_name}: {e}")

            try:
                self.queue.put_nowait(payload)
                self.last_sent_status[machine_name] = norm_status
                self.last_sent_time[machine_name] = now
            except queue.Full:
                pass

    def send_batch_status_update(self, payload_list):
        """Sends batch status payload for ALL machines across all cameras in a single API call."""
        if not payload_list:
            return
        try:
            batch_url = self.backend_url.replace("/machines/status", "/machines/batch_status")
            self.queue.put_nowait({"_is_batch": True, "batch_url": batch_url, "payloads": payload_list})
        except queue.Full:
            pass

    def _worker(self):
        while self.running:
            try:
                item = self.queue.get(timeout=1.0)
                try:
                    if isinstance(item, dict) and item.get("_is_batch"):
                        res = self.session.post(item["batch_url"], json=item["payloads"], timeout=2.5)
                        if res.status_code == 200:
                            logger.info(f"[DB BATCH LOG OK] Updated all {len(item['payloads'])} machine(s) status simultaneously")
                        else:
                            logger.warning(f"Backend batch API returned {res.status_code}: {res.text}")
                    else:
                        res = self.session.post(self.backend_url, json=item, timeout=2.5)
                        if res.status_code == 200:
                            logger.info(f"[DB LOG OK] {item['machine_name']} -> {item['status']}")
                        else:
                            logger.warning(f"Backend API returned status code {res.status_code}: {res.text}")
                except requests.exceptions.Timeout:
                    pass
                except Exception as e:
                    logger.debug(f"Could not connect to FastAPI backend at {self.backend_url} ({e})")
                finally:
                    self.queue.task_done()
            except queue.Empty:
                continue

# Singleton instance for easy import
backend_client = BackendStatusClient()
