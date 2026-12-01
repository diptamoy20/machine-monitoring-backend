import cv2
import numpy as np
import os
import time
import threading
import logging
from collections import deque
import datetime
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from backend_api_client.config import API_BASE_URL
from backend_api_client.machine_api import dispatch_detection_clip, patch_machine_video_url

logger = logging.getLogger("video_recorder")

# Root & Save Paths for the current workspace
PROJECT_ROOT = _PROJECT_ROOT
_STATIC_DIR = os.path.join(PROJECT_ROOT, "backend_server", "app", "static")
VIDEO_SAVE_DIR = os.path.join(_STATIC_DIR, "videos")
IMAGE_SAVE_DIR = os.path.join(_STATIC_DIR, "images")
os.makedirs(VIDEO_SAVE_DIR, exist_ok=True)
os.makedirs(IMAGE_SAVE_DIR, exist_ok=True)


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


class CircularFrameBuffer:
    """
    Thread-safe circular frame buffer that stores up to maxlen frames
    (e.g., 450 frames = ~15 seconds at 30 FPS or ~30 seconds at 15 FPS).
    """
    def __init__(self, maxlen=450):
        self.buffer = deque(maxlen=maxlen)
        self.lock = threading.Lock()

    def append(self, frame):
        if frame is None:
            return
        with self.lock:
            self.buffer.append(frame.copy())

    def get_snapshot(self):
        """Returns a list copy of all frames currently stored in the buffer."""
        with self.lock:
            return list(self.buffer)


class EventVideoRecorder:
    """
    Asynchronous 30-second Event Video Clip Recorder.
    Combines 15 seconds of PRE-BUFFER frames + 15 seconds of POST-RECORD live frames
    into a single 30-second MP4 video file and notifies FastAPI backend.
    """
    def __init__(self, video_dir=VIDEO_SAVE_DIR, image_dir=IMAGE_SAVE_DIR, api_base_url=API_BASE_URL):
        self.video_dir = video_dir
        self.image_dir = image_dir
        self.api_base_url = api_base_url
        os.makedirs(self.video_dir, exist_ok=True)
        os.makedirs(self.image_dir, exist_ok=True)
        self.active_recordings = {}
        self.lock = threading.Lock()

    def trigger_recording(self, machine_name, status, pre_buffer_frames, stream_reader=None, camera_name="Camera_1", fps=15.0, post_duration_sec=15.0, polygon_points=None):
        """
        Triggers a 30-second event video recording task in a background thread.
        Guards against duplicate concurrent recordings for the same machine.
        Per-camera isolation: Records video clips specifically from the given camera stream.
        """
        with self.lock:
            if machine_name in self.active_recordings:
                logger.info(f"[VideoRecorder] Recording already in progress for {machine_name}. Skipping duplicate trigger.")
                return
            self.active_recordings[machine_name] = True

        thread = threading.Thread(
            target=self._record_worker,
            args=(machine_name, status, list(pre_buffer_frames), stream_reader, camera_name, fps, post_duration_sec, polygon_points),
            daemon=True
        )
        thread.start()

    def _record_worker(self, machine_name, status, pre_frames, stream_reader, camera_name, fps, post_duration, polygon_points):
        try:
            timestamp_str = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            clean_name = machine_name.replace(" ", "_").replace("/", "_")
            filename = f"{clean_name}_{status.capitalize()}_{timestamp_str}.mp4"
            filepath = os.path.join(self.video_dir, filename)

            post_frames = []
            start_time = time.time()
            interval = 1.0 / max(1.0, fps)

            logger.info(f"[VideoRecorder] Starting 30s clip recording for {machine_name} ({status}). Pre-frames: {len(pre_frames)}")

            # Collect live frames for post_duration seconds (~15s)
            while time.time() - start_time < post_duration:
                if stream_reader is not None:
                    curr_frame = stream_reader.read() if hasattr(stream_reader, 'read') else None
                    if curr_frame is not None:
                        post_frames.append(curr_frame.copy())
                time.sleep(interval)

            raw_frames = pre_frames + post_frames
            valid_frames = [f for f in raw_frames if f is not None and hasattr(f, 'shape') and len(f.shape) >= 2 and f.size > 0]

            if len(valid_frames) < 10:
                logger.warning(f"[VideoRecorder] Insufficient valid frames ({len(valid_frames)}) for {machine_name}")
                return

            sample_frame = valid_frames[0]
            h, w = sample_frame.shape[:2]

            # Save machine snapshot (cropped to polygon ROI)
            img_filename = f"{clean_name}_{status.capitalize()}_{timestamp_str}.jpg"
            img_path = os.path.join(self.image_dir, img_filename)
            try:
                crop_target = crop_machine_snapshot(sample_frame, polygon_points)
                cv2.imwrite(img_path, crop_target)
                logger.info(f"[VideoRecorder] Saved snapshot: {img_path}")
            except Exception as e:
                logger.warning(f"[VideoRecorder] Failed to save snapshot: {e}")
                img_filename = None

            # Calculate target width & height (max 640px) and enforce EVEN dimensions for FFmpeg encoder compatibility
            target_w = min(640, w)
            target_h = int(h * (target_w / max(1, w)))

            if target_w % 2 != 0: target_w -= 1
            if target_h % 2 != 0: target_h -= 1

            target_w = max(2, target_w)
            target_h = max(2, target_h)

            # Try primary MP4V codec, falling back to AVC1 or XVID if needed
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(filepath, fourcc, fps, (target_w, target_h), isColor=True)

            if not out.isOpened():
                logger.warning(f"[VideoRecorder] 'mp4v' codec failed for {filepath}. Trying 'avc1'...")
                fourcc = cv2.VideoWriter_fourcc(*'avc1')
                out = cv2.VideoWriter(filepath, fourcc, fps, (target_w, target_h), isColor=True)

            if not out.isOpened():
                logger.warning(f"[VideoRecorder] 'avc1' codec failed. Falling back to 'XVID' AVI format...")
                filepath = filepath.replace(".mp4", ".avi")
                filename = filename.replace(".mp4", ".avi")
                fourcc = cv2.VideoWriter_fourcc(*'XVID')
                out = cv2.VideoWriter(filepath, fourcc, fps, (target_w, target_h), isColor=True)

            if not out.isOpened():
                logger.error(f"[VideoRecorder] Could not open OpenCV VideoWriter for {filepath}")
                return

            written_count = 0
            for frame in valid_frames:
                try:
                    if len(frame.shape) == 2:
                        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                    elif frame.shape[2] == 4:
                        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

                    if frame.shape[:2] != (target_h, target_w):
                        frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)

                    if frame.dtype != np.uint8:
                        frame = frame.astype(np.uint8)

                    out.write(frame)
                    written_count += 1
                except Exception as err:
                    logger.warning(f"[VideoRecorder] Error writing frame: {err}")

            out.release()

            # Verify saved file size is at least 30KB
            if not os.path.exists(filepath) or os.path.getsize(filepath) < 30000:
                logger.warning(f"[VideoRecorder] Resulting file for {machine_name} is corrupt/empty ({written_count} frames written). Removing {filepath}")
                if os.path.exists(filepath):
                    try: os.remove(filepath)
                    except Exception: pass
                return

            # Transcode to standard HTML5 H.264 (yuv420p + libx264 + faststart) if ffmpeg is available
            import subprocess
            h264_filepath = filepath.replace(".mp4", "_h264.mp4")
            try:
                cmd = [
                    "ffmpeg", "-y", "-i", filepath,
                    "-c:v", "libx264",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    h264_filepath
                ]
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                if res.returncode == 0 and os.path.exists(h264_filepath) and os.path.getsize(h264_filepath) > 1000:
                    os.replace(h264_filepath, filepath)
                    logger.info(f"[VideoRecorder] Transcoded {filename} to H.264 HTML5 format successfully.")
                else:
                    if os.path.exists(h264_filepath):
                        os.remove(h264_filepath)
            except Exception as trans_err:
                logger.warning(f"[VideoRecorder] FFmpeg H.264 transcode warning: {trans_err}")

            logger.info(f"[VideoRecorder] Saved 30s video clip for {machine_name} ({written_count} frames) at: {filepath}")

            # Notify FastAPI backend
            video_url = f"/static/videos/{filename}?t={int(time.time())}"
            image_url = f"/static/images/{img_filename}" if img_filename else None
            self._notify_backend(machine_name, status, video_url, image_url)

        except Exception as e:
            logger.error(f"[VideoRecorder] Error recording video for {machine_name}: {e}")
        finally:
            with self.lock:
                self.active_recordings.pop(machine_name, None)

    def _notify_backend(self, machine_id, status, video_url, image_url=None):
        dispatch_detection_clip(
            machine_id=machine_id,
            status=status,
            video_url=video_url,
            image_url=image_url,
            api_base_url=self.api_base_url,
        )


class ContinuousVideoRecorder:
    """
    Continuous 24-Hour Camera Video Recorder.
    Periodically flushes rolling camera video snippets into MP4 video files,
    transcoding them to standard HTML5 format and updating machine video URLs.
    """
    def __init__(self, video_dir=VIDEO_SAVE_DIR, api_base_url=API_BASE_URL):
        self.video_dir = video_dir
        self.api_base_url = api_base_url
        os.makedirs(self.video_dir, exist_ok=True)
        self.last_record_time = {}
        self.lock = threading.Lock()
        self.active_writers = set()

    def check_and_record(self, camera_name, machine_names, frame_buffer, fps=15.0, interval_sec=60.0):
        now = time.time()
        with self.lock:
            last_t = self.last_record_time.get(camera_name, 0)
            if now - last_t < interval_sec or camera_name in self.active_writers:
                return
            self.last_record_time[camera_name] = now
            self.active_writers.add(camera_name)

        frames = frame_buffer.get_snapshot() if hasattr(frame_buffer, 'get_snapshot') else []
        thread = threading.Thread(
            target=self._record_worker,
            args=(camera_name, list(machine_names), frames, fps),
            daemon=True
        )
        thread.start()

    def _record_worker(self, camera_name, machine_names, raw_frames, fps):
        try:
            timestamp_str = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            clean_cam = camera_name.replace(" ", "_").replace("/", "_").replace("(", "").replace(")", "").lower()
            filename = f"{clean_cam}_{timestamp_str}.mp4"
            filepath = os.path.join(self.video_dir, filename)

            valid_frames = [f for f in raw_frames if f is not None and hasattr(f, 'shape') and len(f.shape) >= 2 and f.size > 0]
            if len(valid_frames) < 10:
                logger.warning(f"[24hVideoRecorder] Insufficient valid frames ({len(valid_frames)}) for {camera_name}")
                return

            sample_frame = valid_frames[0]
            h, w = sample_frame.shape[:2]

            target_w = min(640, w)
            target_h = int(h * (target_w / max(1, w)))

            if target_w % 2 != 0: target_w -= 1
            if target_h % 2 != 0: target_h -= 1

            target_w = max(2, target_w)
            target_h = max(2, target_h)

            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(filepath, fourcc, fps, (target_w, target_h), isColor=True)

            if not out.isOpened():
                fourcc = cv2.VideoWriter_fourcc(*'avc1')
                out = cv2.VideoWriter(filepath, fourcc, fps, (target_w, target_h), isColor=True)

            if not out.isOpened():
                logger.error(f"[24hVideoRecorder] Could not open OpenCV VideoWriter for {filepath}")
                return

            written_count = 0
            for frame in valid_frames:
                try:
                    if len(frame.shape) == 2:
                        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                    elif frame.shape[2] == 4:
                        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

                    if frame.shape[:2] != (target_h, target_w):
                        frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)

                    if frame.dtype != np.uint8:
                        frame = frame.astype(np.uint8)

                    out.write(frame)
                    written_count += 1
                except Exception as err:
                    logger.warning(f"[24hVideoRecorder] Error writing frame: {err}")

            out.release()

            if not os.path.exists(filepath) or os.path.getsize(filepath) < 30000:
                logger.warning(f"[24hVideoRecorder] Corrupt/empty video file for {camera_name}. Removing {filepath}")
                if os.path.exists(filepath):
                    try: os.remove(filepath)
                    except Exception: pass
                return

            # Transcode to H.264 if ffmpeg is available
            import subprocess
            h264_filepath = filepath.replace(".mp4", "_h264.mp4")
            try:
                cmd = [
                    "ffmpeg", "-y", "-i", filepath,
                    "-c:v", "libx264",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    h264_filepath
                ]
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                if res.returncode == 0 and os.path.exists(h264_filepath) and os.path.getsize(h264_filepath) > 1000:
                    os.replace(h264_filepath, filepath)
                    logger.info(f"[24hVideoRecorder] Transcoded {filename} to H.264 HTML5 format successfully.")
                else:
                    if os.path.exists(h264_filepath):
                        os.remove(h264_filepath)
            except Exception as trans_err:
                logger.warning(f"[24hVideoRecorder] FFmpeg H.264 transcode warning: {trans_err}")

            video_url = f"/static/videos/{filename}?t={int(time.time())}"
            logger.info(f"[24hVideoRecorder] Saved continuous 24h video segment for {camera_name} -> {filepath}")

            # Dispatch video_url update to backend API for all machines on this camera
            for m_id in machine_names:
                patch_machine_video_url(
                    machine_id=m_id,
                    video_url=video_url,
                    api_base_url=self.api_base_url,
                )

        except Exception as e:
            logger.error(f"[24hVideoRecorder] Error in _record_worker for {camera_name}: {e}")
        finally:
            with self.lock:
                self.active_writers.discard(camera_name)


# Singleton instances
event_video_recorder = EventVideoRecorder()
continuous_video_recorder = ContinuousVideoRecorder()
