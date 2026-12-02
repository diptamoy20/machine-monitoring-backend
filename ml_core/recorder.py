"""
Enhanced ClipRecorder incorporating pre-buffering (CircularFrameBuffer),
machine ROI cropping, even-dimension encoding, and resilient codec fallbacks.
Preserves the exact interface expected by factory_analytics/main_live.py.
"""

import cv2
import os
import time
import shutil
import subprocess
import sys
import threading
from datetime import datetime
from collections import deque
import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from ml_core.api_client.machine_api import notify_machine_snapshot, dispatch_detection_clip

RECAPTURE_INTERVAL_SECONDS = 600  # 10 minutes


def crop_machine_snapshot(frame, polygon_points=None):
    """
    Crops & zooms into machine polygon ROI with +20% margin padding.
    """
    if frame is None or polygon_points is None or len(polygon_points) < 3:
        return frame

    try:
        h, w = frame.shape[:2]
        pts = np.array(polygon_points, dtype=np.int32)
        x, y, roi_w, roi_h = cv2.boundingRect(pts)

        pad_x = int(roi_w * 0.20) + 15
        pad_y = int(roi_h * 0.20) + 15

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + roi_w + pad_x)
        y2 = min(h, y + roi_h + pad_y)

        cropped = frame[y1:y2, x1:x2]
        if cropped.size > 0:
            return cropped
    except Exception:
        pass
    return frame


class ClipRecorder:
    def __init__(self, detection_dir, final_dir, final_image_dir, record_seconds, api_base_url, machine_id,
                 cam_ip=None, cam_channel=None, recapture_interval_seconds=RECAPTURE_INTERVAL_SECONDS,
                 polygon_points=None):
        self.detection_dir = detection_dir
        self.final_dir = final_dir
        self.final_image_dir = final_image_dir
        self.record_seconds = record_seconds
        self.api_base_url = api_base_url
        self.machine_id = machine_id
        self.cam_ip = cam_ip
        self.cam_channel = cam_channel
        self.recapture_interval_seconds = recapture_interval_seconds
        self.polygon_points = polygon_points

        os.makedirs(self.detection_dir, exist_ok=True)
        os.makedirs(self.final_dir, exist_ok=True)
        os.makedirs(self.final_image_dir, exist_ok=True)

        # Thread-safe circular frame buffer for 15s pre-event capture
        self.pre_buffer = deque(maxlen=225)
        self.buffer_lock = threading.Lock()

        self.recording = False
        self.post_frames = []
        self.declared_fps = 15.0
        self.start_time = None
        self.filename = None
        self.final_path = None
        self.image_path = None

        self.last_captured_status = None
        self.last_captured_time = None
        self._stop_lock = threading.Lock()

    def _generate_filenames(self, status):
        now = datetime.now()
        timestamp = now.strftime("%Y-%m-%d_%H-%M-%S")
        status_label = status.capitalize()
        base_name = f"{self.machine_id}_{status_label}_{timestamp}"

        if self.cam_channel:
            base_name = f"{base_name}_{self.cam_channel}"

        video_final_path = os.path.join(self.final_dir, base_name + ".mp4")
        image_final_path = os.path.join(self.final_image_dir, base_name + ".jpg")
        return video_final_path, image_final_path, base_name

    def _should_capture(self, status):
        if self.last_captured_status is None:
            return True
        if status != self.last_captured_status:
            return True
        elapsed_since_last = time.time() - (self.last_captured_time or 0)
        return elapsed_since_last >= self.recapture_interval_seconds

    def maybe_start(self, frame, fps, should_trigger, status):
        # Continually buffer frame for pre-event capture
        if frame is not None:
            with self.buffer_lock:
                self.pre_buffer.append(frame.copy())

        if self.recording or not should_trigger:
            return

        if not self._should_capture(status):
            return

        self.final_path, self.image_path, base_name = self._generate_filenames(status)
        self.declared_fps = max(1.0, float(fps))
        self.start_time = time.time()
        self.recording = True
        self.post_frames = []
        self.last_captured_status = status
        self.last_captured_time = time.time()

        # Capture and save machine snapshot immediately
        try:
            crop_target = crop_machine_snapshot(frame, self.polygon_points)
            cv2.imwrite(self.image_path, crop_target)
            print(f"[SNAPSHOT SAVED] {self.machine_id} -> {self.image_path}")
            self._notify_snapshot(status)
        except Exception as e:
            print(f"[SNAPSHOT FAILED] {self.machine_id}: {e}")

        print(f"[RECORDING STARTED] {self.machine_id} status={status} (Pre-buffered {len(self.pre_buffer)} frames)")

    def write_if_recording(self, frame):
        if not self.recording:
            return
        if frame is not None:
            self.post_frames.append(frame.copy())

        elapsed = time.time() - self.start_time
        if elapsed >= self.record_seconds:
            self.stop(early=False)

    def force_stop_if_recording(self):
        if self.recording:
            print(f"[RECORDING FORCE-STOPPED] {self.machine_id}")
            self.stop(early=True)

    def stop(self, early=True):
        with self._stop_lock:
            if not self.recording:
                return
            self.recording = False

            with self.buffer_lock:
                pre_copy = list(self.pre_buffer)
            post_copy = list(self.post_frames)
            self.post_frames = []

            # Asynchronously encode and dispatch in background thread
            threading.Thread(
                target=self._async_encode_and_save,
                args=(pre_copy + post_copy, self.final_path, self.image_path, self.declared_fps, self.machine_id, self.last_captured_status),
                daemon=True
            ).start()

    def _async_encode_and_save(self, frames, final_path, image_path, fps, machine_id, status):
        valid = [f for f in frames if f is not None and hasattr(f, 'shape') and len(f.shape) >= 2 and f.size > 0]
        if len(valid) < 10:
            print(f"[RECORDING SKIPPED] {machine_id} - insufficient frames ({len(valid)})")
            return

        h, w = valid[0].shape[:2]
        target_w = min(640, w)
        target_h = int(h * (target_w / max(1, w)))
        if target_w % 2 != 0: target_w -= 1
        if target_h % 2 != 0: target_h -= 1

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(final_path, fourcc, fps, (target_w, target_h), isColor=True)
        if not out.isOpened():
            fourcc = cv2.VideoWriter_fourcc(*'avc1')
            out = cv2.VideoWriter(final_path, fourcc, fps, (target_w, target_h), isColor=True)

        if not out.isOpened():
            print(f"[RECORDING ERROR] Could not open VideoWriter for {final_path}")
            return

        for f in valid:
            try:
                if len(f.shape) == 2:
                    f = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
                elif f.shape[2] == 4:
                    f = cv2.cvtColor(f, cv2.COLOR_BGRA2BGR)
                if f.shape[:2] != (target_h, target_w):
                    f = cv2.resize(f, (target_w, target_h), interpolation=cv2.INTER_AREA)
                out.write(f)
            except Exception:
                pass
        out.release()

        # Validate file
        if not os.path.exists(final_path) or os.path.getsize(final_path) < 30000:
            print(f"[RECORDING WARNING] Corrupt/empty file: {final_path}")
            if os.path.exists(final_path):
                try: os.remove(final_path)
                except Exception: pass
            return

        # Attempt H.264 transcode if ffmpeg exists
        h264_tmp = final_path.replace(".mp4", "_h264.mp4")
        try:
            cmd = ["ffmpeg", "-y", "-i", final_path, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", h264_tmp]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if res.returncode == 0 and os.path.exists(h264_tmp) and os.path.getsize(h264_tmp) > 1000:
                os.replace(h264_tmp, final_path)
        except Exception:
            if os.path.exists(h264_tmp):
                try: os.remove(h264_tmp)
                except Exception: pass

        print(f"[RECORDING SAVED] {machine_id} -> {final_path}")
        self._dispatch_api(machine_id, status, final_path, image_path)

    def _notify_snapshot(self, status):
        if not self.api_base_url or not self.image_path or not os.path.exists(self.image_path):
            return
        image_name = os.path.basename(self.image_path)
        image_url = f"/static/images/{image_name}"
        notify_machine_snapshot(
            machine_id=self.machine_id,
            status=status,
            image_url=image_url,
            api_base_url=self.api_base_url,
        )

    def _dispatch_api(self, machine_id, status, final_path, image_path):
        base_name = os.path.basename(final_path)
        video_url = f"/static/videos/{base_name}?t={int(time.time())}"
        image_url = f"/static/images/{os.path.basename(image_path)}" if (image_path and os.path.exists(image_path)) else None
        dispatch_detection_clip(
            machine_id=machine_id,
            status=status,
            video_url=video_url,
            image_url=image_url,
            api_base_url=self.api_base_url,
        )
