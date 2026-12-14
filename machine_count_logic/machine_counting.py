from collections import deque
from datetime import datetime
import json
import os
import queue
import threading
import time
import urllib.error
import urllib.request
from ultralytics import YOLO
import supervision as sv
import cv2
import numpy as np

import config
from rtsp_reader import RtspStreamReader


class StrokeCounter:
    """Counts up/down press strokes using hysteresis to ignore jitter."""

    def __init__(self, count_on="down", hysteresis=3.0, smooth_alpha=0.45, history_len=140):
        self.count_on = count_on
        self.hysteresis = float(hysteresis)
        self.smooth_alpha = float(smooth_alpha)
        self.history = deque(maxlen=history_len)
        self.count_events = deque(maxlen=history_len)
        self.reset()

    def reset(self):
        self.count = 0
        self.ema_y = None
        self.min_y = None
        self.max_y = None
        self.direction = None
        self.history.clear()
        self.count_events.clear()

    def update(self, raw_y):
        if raw_y is None:
            self.history.append(None)
            self.count_events.append(False)
            return False

        if self.ema_y is None:
            self.ema_y = float(raw_y)
            self.min_y = self.ema_y
            self.max_y = self.ema_y
        else:
            self.ema_y = (
                self.smooth_alpha * float(raw_y)
                + (1.0 - self.smooth_alpha) * self.ema_y
            )

        y = self.ema_y
        counted = False

        if self.direction != "down" and y >= self.min_y + self.hysteresis:
            self.direction = "down"
            self.max_y = y
            if self.count_on == "down":
                self.count += 1
                counted = True
        elif self.direction != "up" and y <= self.max_y - self.hysteresis:
            self.direction = "up"
            self.min_y = y
            if self.count_on == "up":
                self.count += 1
                counted = True

        if self.direction == "down":
            self.max_y = max(self.max_y, y)
        elif self.direction == "up":
            self.min_y = min(self.min_y, y)
        else:
            self.min_y = min(self.min_y, y)
            self.max_y = max(self.max_y, y)

        self.history.append(y)
        self.count_events.append(counted)
        return counted


ANCHOR_MAP = {
    "center": sv.Position.CENTER,
    "bottom_left": sv.Position.BOTTOM_LEFT,
    "bottom_center": sv.Position.BOTTOM_CENTER,
    "top_center": sv.Position.TOP_CENTER,
}


def get_anchor_point(xyxy, anchor_name):
    x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
    if anchor_name == "bottom_left":
        return x1, y2
    if anchor_name == "bottom_center":
        return (x1 + x2) * 0.5, y2
    if anchor_name == "top_center":
        return (x1 + x2) * 0.5, y1
    return (x1 + x2) * 0.5, (y1 + y2) * 0.5


def load_mc001_roi_polygon():
    """Load MC-001 ROI polygon from roi_config.json (in 1280x720 reference space)."""
    if not getattr(config, "USE_ROI_FILTER", False):
        return None
    roi_path = getattr(config, "ROI_CONFIG_PATH", "")
    if not roi_path or not os.path.exists(roi_path):
        return None
    try:
        with open(roi_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        channel = getattr(config, "ROI_CHANNEL", "channel_24")
        mc_id = getattr(config, "ROI_MACHINE_ID", "MC-001")
        for entry in data.get(channel, []):
            if entry.get("machine_id") == mc_id and entry.get("points"):
                pts = np.array(entry["points"], dtype=np.float32)
                fw = getattr(config, "FRAME_WIDTH", 1280)
                fh = getattr(config, "FRAME_HEIGHT", 720)
                if fw and fh and (fw != 1280 or fh != 720):
                    pts[:, 0] *= float(fw) / 1280.0
                    pts[:, 1] *= float(fh) / 720.0
                return pts.astype(np.int32)
    except Exception as exc:
        print(f"[ROI LOAD ERROR] {exc}")
    return None


def filter_detections_by_roi(detections, roi_polygon):
    """Keep only detections whose bounding-box center lies inside roi_polygon."""
    if roi_polygon is None or len(detections) == 0:
        return detections
    keep_mask = []
    for xyxy in detections.xyxy:
        cx = float((xyxy[0] + xyxy[2]) * 0.5)
        cy = float((xyxy[1] + xyxy[3]) * 0.5)
        inside = cv2.pointPolygonTest(roi_polygon, (cx, cy), False) >= 0
        keep_mask.append(inside)
    return detections[np.array(keep_mask, dtype=bool)]


class LockedTrackSelector:
    """
    Locks onto the primary ByteTrack detection ID inside MC-001's ROI.
    Ignores secondary/next detection IDs while the locked ID is active, and
    requires a new ID to persist for `min_track_frames` before locking onto it.
    """

    def __init__(self, min_track_frames=5):
        self.min_track_frames = max(1, int(min_track_frames))
        self.locked_id = None
        self.seen_counts = {}

    def select(self, detections):
        """Return index of the selected detection in `detections`, or None."""
        if len(detections) == 0:
            return None

        tracker_ids = detections.tracker_id
        if tracker_ids is None:
            return max(
                range(len(detections)),
                key=lambda i: float(detections.confidence[i])
                if detections.confidence is not None
                else 1.0,
            )

        present_ids = [int(tid) for tid in tracker_ids if tid is not None]
        for tid in list(self.seen_counts.keys()):
            if tid not in present_ids:
                del self.seen_counts[tid]
        for tid in present_ids:
            self.seen_counts[tid] = self.seen_counts.get(tid, 0) + 1

        # 1. If locked ID is still present, keep it exclusively and ignore other IDs
        if self.locked_id is not None:
            for i, tid in enumerate(tracker_ids):
                if tid is not None and int(tid) == self.locked_id:
                    return i
            # Locked ID disappeared; clear lock so a persistent new ID can take over
            self.locked_id = None

        # 2. Pick a candidate ID that has persisted for at least min_track_frames
        candidates = [
            (i, int(tid))
            for i, tid in enumerate(tracker_ids)
            if tid is not None and self.seen_counts.get(int(tid), 0) >= self.min_track_frames
        ]
        if not candidates:
            return None

        best_i, best_tid = max(
            candidates,
            key=lambda item: float(detections.confidence[item[0]])
            if detections.confidence is not None
            else 1.0,
        )
        self.locked_id = best_tid
        return best_i


def draw_stroke_graph(frame, stroke_counter):
    """Draw a live signal graph in the bottom-left corner for stroke tuning."""
    h, w = frame.shape[:2]
    graph_w = min(340, max(200, w // 3))
    graph_h = 120
    x0 = 20
    y0 = h - 45 - graph_h
    if y0 < 60:
        return

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + graph_w, y0 + graph_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.rectangle(frame, (x0, y0), (x0 + graph_w, y0 + graph_h), (110, 110, 110), 1)

    valid_vals = [v for v in stroke_counter.history if v is not None]
    dir_label = stroke_counter.direction or "-"
    header = (
        f"Stroke ({stroke_counter.count_on}) | dir:{dir_label} | hyst:{stroke_counter.hysteresis:.0f}px"
    )
    cv2.putText(
        frame,
        header,
        (x0 + 8, y0 + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )

    if len(valid_vals) < 2:
        cv2.putText(
            frame,
            "Waiting for press signal...",
            (x0 + 8, y0 + graph_h // 2 + 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (160, 160, 160),
            1,
            cv2.LINE_AA,
        )
        return

    v_min = min(valid_vals)
    v_max = max(valid_vals)
    span = max(v_max - v_min, stroke_counter.hysteresis * 2.0, 20.0)
    pad = span * 0.12
    lo = v_min - pad
    hi = v_max + pad

    plot_top = y0 + 26
    plot_bot = y0 + graph_h - 10
    plot_h = max(1, plot_bot - plot_top)
    n_pts = len(stroke_counter.history)
    max_len = stroke_counter.history.maxlen or n_pts

    pts = []
    for i, (val, is_count) in enumerate(
        zip(stroke_counter.history, stroke_counter.count_events)
    ):
        px = x0 + 8 + int((i / max(1, max_len - 1)) * (graph_w - 16))
        if val is None:
            pts.append(None)
            continue
        # Image y increases downward, so map smaller y (higher) to top of graph
        norm = (val - lo) / max(1e-6, hi - lo)
        py = plot_top + int(norm * plot_h)
        pts.append((px, py))
        if is_count:
            cv2.line(frame, (px, plot_top), (px, plot_bot), (0, 220, 255), 1)
            cv2.circle(frame, (px, py), 4, (0, 255, 0), -1)

    for i in range(1, len(pts)):
        if pts[i - 1] is not None and pts[i] is not None:
            cv2.line(frame, pts[i - 1], pts[i], (0, 165, 255), 1, cv2.LINE_AA)


def get_payload_status(current_count, recent_counts):
    """Return 'offline' when the previous two payloads share the same count as current_count."""
    count_val = int(current_count)
    if (
        len(recent_counts) >= 2
        and recent_counts[-1] == count_val
        and recent_counts[-2] == count_val
    ):
        return "offline"
    return "running"


def create_payload(count, status="running", machine_id=config.MACHINE_ID):
    return {
        "machine_id": machine_id,
        "count": int(count),
        "timestamp": datetime.now().isoformat(sep=" "),
        "status": status,
    }


def main():
    model = YOLO(config.MODEL_PATH)
    anchor_pos = ANCHOR_MAP[config.ANCHOR]

    box_annotator = sv.PolygonAnnotator()
    label_annotator = sv.LabelAnnotator()
    dot_annotator = sv.DotAnnotator(position=anchor_pos, radius=config.DOT_RADIUS)

    raw_source = str(config.VIDEO_SOURCE).strip()
    is_rtsp = raw_source.lower().startswith("rtsp://")
    reader = None
    cap = None

    if is_rtsp:
        reader = RtspStreamReader(
            raw_source,
            frame_timeout=config.RTSP_FRAME_TIMEOUT,
            use_gstreamer=config.RTSP_USE_GSTREAMER,
        )
        reader.start()
    else:
        source = int(raw_source) if raw_source.isdigit() else config.VIDEO_SOURCE
        cap = cv2.VideoCapture(source)

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    log_stem, log_ext = os.path.splitext(config.PAYLOAD_LOG_FILE)
    PAYLOAD_LOG_PATH = os.path.join(
        BASE_DIR, f"{log_stem}_{config.MACHINE_ID}{log_ext or '.json'}"
    )

    stroke_counter = StrokeCounter(
        count_on=config.COUNT_ON,
        hysteresis=config.HYSTERESIS,
        smooth_alpha=config.SMOOTH_ALPHA,
        history_len=config.HISTORY_LEN,
    )
    roi_polygon = load_mc001_roi_polygon()
    byte_tracker = sv.ByteTrack()
    track_selector = LockedTrackSelector(
        min_track_frames=getattr(config, "MIN_TRACK_FRAMES", 5)
    )

    last_payload_time = time.monotonic()
    recent_payload_counts = []
    payload_queue = queue.Queue(maxsize=100)

    def _deliver_payload(payload):
        """Persist count payload to per-machine JSON and POST it to the FastAPI backend."""
        records = []
        if os.path.exists(PAYLOAD_LOG_PATH):
            try:
                with open(PAYLOAD_LOG_PATH, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, list):
                    records = loaded
            except (OSError, ValueError):
                records = []

        records.append(payload)
        with open(PAYLOAD_LOG_PATH, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)

        if config.BACKEND_API_URL:
            req = urllib.request.Request(
                config.BACKEND_API_URL,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=config.API_TIMEOUT_SECONDS) as resp:
                    print(f"[PAYLOAD -> API {resp.status}] {payload}")
                    return
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                print(f"[PAYLOAD API ERROR] {exc} | saved locally: {payload}")
                return

        print(f"[PAYLOAD] {payload}")

    def _payload_worker():
        while True:
            item = payload_queue.get()
            if item is None:
                payload_queue.task_done()
                break
            try:
                _deliver_payload(item)
            except Exception as exc:
                print(f"[PAYLOAD WORKER ERROR] {exc}")
            finally:
                payload_queue.task_done()

    payload_thread = threading.Thread(target=_payload_worker, daemon=True)
    payload_thread.start()

    def send_payload(payload):
        """Enqueue payload without blocking the YOLO/RTSP capture loop."""
        try:
            payload_queue.put_nowait(payload)
        except queue.Full:
            print(f"[PAYLOAD DROPPED] Queue full: {payload}")

    if config.SHOW_WINDOW:
        cv2.namedWindow(config.WINDOW_NAME)

    try:
        while True:
            if is_rtsp:
                frame = reader.read()
                if frame is None:
                    if config.SHOW_WINDOW:
                        key = cv2.waitKey(10) & 0xFF
                        if key in (ord("q"), 27):
                            break
                    else:
                        time.sleep(0.01)
                    continue
            else:
                ret, frame = cap.read()
                if not ret:
                    break

            if config.FRAME_WIDTH is not None and config.FRAME_HEIGHT is not None:
                frame = cv2.resize(frame, (int(config.FRAME_WIDTH), int(config.FRAME_HEIGHT)))

            results = model.predict(source=frame, conf=config.CONF_THRESHOLD, verbose=False)
            detections = sv.Detections.from_ultralytics(results[0])
            detections = filter_detections_by_roi(detections, roi_polygon)
            detections = byte_tracker.update_with_detections(detections)

            raw_y = None
            selected_idx = track_selector.select(detections)
            if selected_idx is not None:
                _, raw_y = get_anchor_point(detections.xyxy[selected_idx], config.ANCHOR)
            stroke_counter.update(raw_y)
            total_count = stroke_counter.count

            now = time.monotonic()
            if now - last_payload_time >= config.PAYLOAD_INTERVAL_SECONDS:
                status = get_payload_status(total_count, recent_payload_counts)
                send_payload(create_payload(total_count, status=status))
                recent_payload_counts.append(int(total_count))
                last_payload_time = now

            if config.SHOW_WINDOW:
                labels = []
                tids = detections.tracker_id if detections.tracker_id is not None else [None] * len(detections)
                for class_id, confidence, tid in zip(detections.class_id, detections.confidence, tids):
                    class_name = model.names.get(int(class_id), str(class_id))
                    tid_tag = f"#{int(tid)} " if tid is not None else ""
                    labels.append(f"{tid_tag}{class_name} {confidence:.2f}")

                annotated_frame = frame.copy()
                if roi_polygon is not None:
                    cv2.polylines(annotated_frame, [roi_polygon], True, (255, 215, 0), 1, cv2.LINE_AA)
                annotated_frame = box_annotator.annotate(
                    scene=annotated_frame, detections=detections
                )
                annotated_frame = label_annotator.annotate(
                    scene=annotated_frame, detections=detections, labels=labels
                )
                annotated_frame = dot_annotator.annotate(
                    scene=annotated_frame, detections=detections
                )

                draw_stroke_graph(annotated_frame, stroke_counter)

                locked_str = f"#{track_selector.locked_id}" if track_selector.locked_id is not None else "-"
                count_text = (
                    f"Mode: stroke | ID:{locked_str} | Det:{len(detections)} | Count:{total_count}"
                )
                cv2.putText(
                    annotated_frame,
                    count_text,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    annotated_frame,
                    "R: Reset count | Q: Quit",
                    (20, annotated_frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                cv2.imshow(config.WINDOW_NAME, annotated_frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("r"):
                    stroke_counter.reset()
                    recent_payload_counts.clear()
                elif key in (ord("q"), 27):
                    break
    finally:
        payload_queue.put(None)
        payload_thread.join(timeout=2.0)
        if reader is not None:
            reader.stop()
        if cap is not None:
            cap.release()
        if config.SHOW_WINDOW:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
