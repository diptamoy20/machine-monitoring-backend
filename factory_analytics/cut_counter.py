"""
Cut Counter & Boundary Line Action Engine for Factory Cutting Machines (MC-002..MC-006).

Features:
- Loads cut/ROI reference settings from `cut_config.json` (including `image_size`).
- Loads per-machine cutting boundary lines from `cut_boundaries.json` and scales
  coordinates automatically if the live frame resolution differs from `image_size`.
- Detects when a moving machine's YOLO bounding box touches or intersects the line.
- Debounced state machine: counts +1 cut per physical cutting stroke.
- Thread/process-safe atomic persistence to `cut_counts.json` using file locking
  and read-merge-write so multi-camera worker processes never overwrite each other.
"""

import os
import json
import time
from datetime import datetime
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional

try:
    import fcntl
except ImportError:
    fcntl = None

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CUT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "cut_config.json")
CONFIG_PATH = os.path.join(PROJECT_ROOT, "cut_boundaries.json")
COUNTS_PATH = os.path.join(PROJECT_ROOT, "cut_counts.json")
CUT_LOG_PATH = os.path.join(PROJECT_ROOT, "cut_log.txt")

CUTTING_MACHINES = ["MC-002", "MC-003", "MC-004", "MC-005", "MC-006"]
ACTIVE_TIMEOUT_SECONDS = 120.0
DEFAULT_IMAGE_SIZE = [1280, 720]

DEFAULT_BOUNDARIES = {
    "MC-002": {"channel": 24, "line": []},
    "MC-003": {"channel": 24, "line": []},
    "MC-004": {"channel": 23, "line": []},
    "MC-005": {"channel": 23, "line": []},
    "MC-006": {"channel": 23, "line": []}
}


def _ccw(A: Tuple[float, float], B: Tuple[float, float], C: Tuple[float, float]) -> bool:
    """Check counter-clockwise orientation of 3 points."""
    return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])


def _segments_intersect(A: Tuple[float, float], B: Tuple[float, float],
                        C: Tuple[float, float], D: Tuple[float, float]) -> bool:
    """Returns True if segment AB intersects segment CD."""
    return (_ccw(A, C, D) != _ccw(B, C, D)) and (_ccw(A, B, C) != _ccw(A, B, D))


def box_touches_line(box: List[float], line: List[List[float]], tolerance: float = 6.0) -> bool:
    """
    Checks if a bounding box [x1, y1, x2, y2] touches or overlaps line segment [[lx1, ly1], [lx2, ly2]].
    Includes a small pixel tolerance margin for reliable edge-touch detection.
    """
    if not line or len(line) < 2:
        return False

    bx1, by1, bx2, by2 = box[:4]
    bx1 -= tolerance
    by1 -= tolerance
    bx2 += tolerance
    by2 += tolerance

    (lx1, ly1), (lx2, ly2) = (line[0][0], line[0][1]), (line[1][0], line[1][1])

    if (bx1 <= lx1 <= bx2 and by1 <= ly1 <= by2) or (bx1 <= lx2 <= bx2 and by1 <= ly2 <= by2):
        return True

    box_edges = [
        ((bx1, by1), (bx2, by1)),
        ((bx2, by1), (bx2, by2)),
        ((bx2, by2), (bx1, by2)),
        ((bx1, by2), (bx1, by1)),
    ]

    p1, p2 = (lx1, ly1), (lx2, ly2)
    for e1, e2 in box_edges:
        if _segments_intersect(p1, p2, e1, e2):
            return True

    return False


def get_today_cut_counts(counts_path: str = COUNTS_PATH) -> Dict[str, int]:
    """Read today's (DD-MM-YY) date-wise cut counts per machine from cut_counts.json."""
    if not os.path.exists(counts_path):
        return {}
    today_key = datetime.now().strftime("%d-%m-%y")
    try:
        with open(counts_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        counts: Dict[str, int] = {}
        for mc_id, val in data.items():
            if isinstance(val, dict):
                day_info = val.get("date_wise", {}).get(today_key, {})
                counts[mc_id] = int(day_info.get("count", 0))
            else:
                counts[mc_id] = 0
        return counts
    except Exception as e:
        print(f"[CUT COUNT READ ERROR] {counts_path}: {e}")
        return {}


class CutBoundaryTracker:
    """
    Live boundary tracking and cut counter engine.
    Hot-reloads boundaries/config on change, scales to frame resolution,
    debounces cut strokes, and uses file-locked read-merge-write persistence.
    """

    def __init__(self, config_path: str = CONFIG_PATH, counts_path: str = COUNTS_PATH,
                 log_path: str = CUT_LOG_PATH, cut_config_path: str = CUT_CONFIG_PATH):
        self.cut_config_path = cut_config_path
        self.config_path = config_path
        self.counts_path = counts_path
        self.log_path = log_path
        self._last_cut_config_mtime = 0.0
        self._last_config_mtime = 0.0
        self._last_counts_mtime = 0.0

        self.reference_image_size: Tuple[int, int] = (DEFAULT_IMAGE_SIZE[0], DEFAULT_IMAGE_SIZE[1])
        self.save_snapshots: bool = False
        self.cooldown_seconds: float = 1.5
        self.clear_frame_threshold: int = 8

        self.boundaries: Dict[str, dict] = {}
        self.counts: Dict[str, int] = {mc: 0 for mc in CUTTING_MACHINES}
        self.last_updated: Dict[str, Optional[str]] = {mc: None for mc in CUTTING_MACHINES}
        self.date_wise_cuts: Dict[str, Dict[str, dict]] = {mc: {} for mc in CUTTING_MACHINES}
        self.is_touching: Dict[str, bool] = {mc: False for mc in CUTTING_MACHINES}
        self.last_cut_time: Dict[str, float] = {mc: 0.0 for mc in CUTTING_MACHINES}
        self.consecutive_clear_frames: Dict[str, int] = {mc: 0 for mc in CUTTING_MACHINES}
        self.last_snapshot_path: Dict[str, Optional[str]] = {mc: None for mc in CUTTING_MACHINES}
        self._dirty_machines: set = set()

        self._load_cut_config()
        self._ensure_config_exists()
        self._load_config()
        self._load_counts()

    def _load_cut_config(self):
        if not os.path.exists(self.cut_config_path):
            return
        try:
            mtime = os.path.getmtime(self.cut_config_path)
            if mtime != self._last_cut_config_mtime:
                with open(self.cut_config_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                img_size = cfg.get("image_size", DEFAULT_IMAGE_SIZE)
                if isinstance(img_size, list) and len(img_size) == 2:
                    self.reference_image_size = (int(img_size[0]), int(img_size[1]))
                self.cooldown_seconds = float(cfg.get("cooldown_seconds", self.cooldown_seconds))
                self.clear_frame_threshold = int(cfg.get("clear_frame_threshold", self.clear_frame_threshold))
                self.save_snapshots = bool(cfg.get("save_snapshots", self.save_snapshots))
                self._last_cut_config_mtime = mtime
        except Exception as e:
            print(f"[CUT TRACKER] Error reading {self.cut_config_path}: {e}")

    def _ensure_config_exists(self):
        if not os.path.exists(self.config_path):
            try:
                with open(self.config_path, "w", encoding="utf-8") as f:
                    json.dump(DEFAULT_BOUNDARIES, f, indent=2)
            except Exception as e:
                print(f"[CUT TRACKER] Error creating default config: {e}")

    def _load_config(self):
        self._load_cut_config()
        if not os.path.exists(self.config_path):
            self.boundaries = DEFAULT_BOUNDARIES.copy()
            return

        try:
            mtime = os.path.getmtime(self.config_path)
            if mtime != self._last_config_mtime:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    self.boundaries = json.load(f)
                self._last_config_mtime = mtime
        except Exception as e:
            print(f"[CUT TRACKER] Error reading {self.config_path}: {e}")

    def _load_counts_from_dict(self, data: dict):
        for mc in CUTTING_MACHINES:
            if mc in data:
                val = data[mc]
                if isinstance(val, dict):
                    self.counts[mc] = int(val.get("count", 0))
                    self.last_updated[mc] = val.get("last_updated")
                    dw = val.get("date_wise", {})
                    self.date_wise_cuts[mc] = dw if isinstance(dw, dict) else {}
                    if self.last_updated[mc] and self.last_cut_time.get(mc, 0.0) == 0.0:
                        try:
                            dt = datetime.strptime(self.last_updated[mc], "%d-%m-%y_%H-%M-%S")
                            self.last_cut_time[mc] = dt.timestamp()
                        except ValueError:
                            pass
                else:
                    self.counts[mc] = int(val)
                    self.last_updated[mc] = None
                    self.date_wise_cuts[mc] = {}

    def _load_counts(self):
        if os.path.exists(self.counts_path):
            try:
                mtime = os.path.getmtime(self.counts_path)
                if mtime != self._last_counts_mtime:
                    with open(self.counts_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    self._load_counts_from_dict(data)
                    self._last_counts_mtime = mtime
            except Exception as e:
                print(f"[CUT TRACKER] Error reading {self.counts_path}: {e}")

    def _scale_line_for_frame(self, line: List[List[float]], frame: Optional[np.ndarray]) -> List[List[float]]:
        if frame is None or not line or len(line) < 2:
            return line
        fh, fw = frame.shape[:2]
        rw, rh = self.reference_image_size
        if rw <= 0 or rh <= 0 or (fw == rw and fh == rh):
            return line
        sx = fw / float(rw)
        sy = fh / float(rh)
        return [[pt[0] * sx, pt[1] * sy] for pt in line]

    def _record_cut_timestamp(self, machine_id: str, cut_number: int):
        """Record real-time date and timestamp for an individual cut event."""
        now_dt = datetime.now()
        date_key = now_dt.strftime("%d-%m-%y")
        time_str = now_dt.strftime("%H:%M:%S")
        timestamp_str = now_dt.strftime("%d-%m-%y_%H-%M-%S")

        self.last_updated[machine_id] = timestamp_str
        machine_dw = self.date_wise_cuts.setdefault(machine_id, {})
        day_entry = machine_dw.setdefault(date_key, {"count": 0, "cuts": []})
        day_entry["count"] = int(day_entry.get("count", 0)) + 1
        day_entry.setdefault("cuts", []).append({
            "cut_number": cut_number,
            "time": time_str,
            "timestamp": timestamp_str,
        })

    def _append_log(self, machine_id: str, count: int, snapshot: str = ""):
        try:
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            snap_info = f" | Snapshot: {snapshot}" if snapshot else ""
            line = f"{ts} | {machine_id} | CUT #{count} DETECTED{snap_info}\n"
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(line)
        except Exception as e:
            print(f"[CUT TRACKER] Error writing {self.log_path}: {e}")

    def save_counts(self):
        lock_path = f"{self.counts_path}.lock"
        lock_file = None
        try:
            if fcntl is not None:
                lock_file = open(lock_path, "w", encoding="utf-8")
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)

            # Read-merge-write so other worker processes' machines are preserved
            disk_data: dict = {}
            if os.path.exists(self.counts_path):
                try:
                    with open(self.counts_path, "r", encoding="utf-8") as f:
                        disk_data = json.load(f)
                except Exception:
                    disk_data = {}

            payload = {}
            for mc in CUTTING_MACHINES:
                if mc in self._dirty_machines or mc not in disk_data:
                    payload[mc] = {
                        "count": self.counts.get(mc, 0),
                        "last_updated": self.last_updated.get(mc),
                        "date_wise": self.date_wise_cuts.get(mc, {}),
                    }
                else:
                    payload[mc] = disk_data[mc]

            tmp_path = f"{self.counts_path}.tmp.{os.getpid()}"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            os.replace(tmp_path, self.counts_path)
            self._dirty_machines.clear()
            self._last_counts_mtime = os.path.getmtime(self.counts_path)
        except Exception as e:
            print(f"[CUT TRACKER] Error saving {self.counts_path}: {e}")
        finally:
            if lock_file is not None:
                try:
                    if fcntl is not None:
                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                    lock_file.close()
                except Exception:
                    pass

    def get_count(self, machine_id: str) -> int:
        self._load_counts()
        return self.counts.get(machine_id, 0)

    def get_all_counts(self) -> Dict[str, int]:
        self._load_counts()
        return dict(self.counts)

    def reset_count(self, machine_id: str):
        if machine_id in self.counts:
            self.counts[machine_id] = 0
            self.last_updated[machine_id] = None
            self.date_wise_cuts[machine_id] = {}
            self.last_cut_time[machine_id] = 0.0
            self._dirty_machines.add(machine_id)
            self.save_counts()

    def is_running(self, machine_id: str, active_timeout: float = ACTIVE_TIMEOUT_SECONDS) -> bool:
        """Return True while cuts are occurring within active_timeout seconds."""
        self._load_counts()
        last_t = self.last_cut_time.get(machine_id, 0.0)
        return last_t > 0.0 and (time.time() - last_t) <= active_timeout

    def get_status(self, machine_id: str, active_timeout: float = ACTIVE_TIMEOUT_SECONDS) -> str:
        """Return 'running' if cuts are active within active_timeout, else 'stopped'."""
        return "running" if self.is_running(machine_id, active_timeout) else "stopped"

    def update(self, machine_id: str, detection_boxes: List[List[float]],
               frame: Optional[np.ndarray] = None) -> bool:
        """
        Updates machine cut state against its boundary line.
        Returns True if a new cut event was triggered on this frame.
        """
        if machine_id not in CUTTING_MACHINES:
            return False

        self._load_config()

        cfg = self.boundaries.get(machine_id)
        if not cfg or "line" not in cfg:
            return False

        line = self._scale_line_for_frame(cfg["line"], frame)
        now = time.time()

        touches = any(box_touches_line(box, line) for box in detection_boxes)
        new_cut_triggered = False

        if touches:
            self.consecutive_clear_frames[machine_id] = 0
            if not self.is_touching[machine_id]:
                if (now - self.last_cut_time[machine_id]) >= self.cooldown_seconds:
                    self._load_counts()
                    self.counts[machine_id] = self.counts.get(machine_id, 0) + 1
                    self._record_cut_timestamp(machine_id, self.counts[machine_id])
                    self.last_cut_time[machine_id] = now
                    self.is_touching[machine_id] = True
                    self._dirty_machines.add(machine_id)
                    new_cut_triggered = True
                    self.save_counts()

                    snap_filename = ""
                    if self.save_snapshots and frame is not None:
                        try:
                            snap_dir = os.path.join(os.path.dirname(os.path.abspath(self.log_path)), "cut_snapshots")
                            os.makedirs(snap_dir, exist_ok=True)
                            ts_str = time.strftime("%Y%m%d_%H%M%S")
                            snap_filename = f"{machine_id}_cut_{self.counts[machine_id]}_{ts_str}.jpg"
                            snap_path = os.path.join(snap_dir, snap_filename)
                            snap_frame = frame.copy()
                            cv2.rectangle(snap_frame, (0, 0), (snap_frame.shape[1], 32), (10, 15, 25), -1)
                            cv2.putText(snap_frame, f"CUT #{self.counts[machine_id]} | {machine_id} | {time.strftime('%Y-%m-%d %H:%M:%S')}",
                                        (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                            cv2.imwrite(snap_path, snap_frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                            self.last_snapshot_path[machine_id] = snap_path
                        except Exception as e:
                            print(f"[CUT TRACKER] Snapshot error: {e}")

                    self._append_log(machine_id, self.counts[machine_id], snapshot=snap_filename)
                    print(f"[CUT COUNTER] {machine_id} CUT #{self.counts[machine_id]} DETECTED! {snap_filename}", flush=True)
                else:
                    self.is_touching[machine_id] = True
        else:
            self.consecutive_clear_frames[machine_id] += 1
            if self.consecutive_clear_frames[machine_id] >= self.clear_frame_threshold:
                self.is_touching[machine_id] = False

        return new_cut_triggered

    def draw_overlay(self, frame: np.ndarray, channel: int, machine_id: Optional[str] = None) -> np.ndarray:
        """Draws active boundary lines, endpoints, and cut counter badges on the camera feed."""
        self._load_config()
        now = time.time()
        ch_num = int(str(channel).replace("channel_", "")) if "channel_" in str(channel) else int(channel)

        for mc_id, cfg in self.boundaries.items():
            if mc_id not in CUTTING_MACHINES:
                continue
            if machine_id is not None and mc_id != machine_id:
                continue
            cfg_ch = cfg.get("channel", 23)
            cfg_ch_num = int(str(cfg_ch).replace("channel_", "")) if "channel_" in str(cfg_ch) else int(cfg_ch)
            if cfg_ch_num != ch_num:
                continue

            raw_line = cfg.get("line")
            if not raw_line or len(raw_line) < 2:
                continue

            line = self._scale_line_for_frame(raw_line, frame)
            pt1 = (int(line[0][0]), int(line[0][1]))
            pt2 = (int(line[1][0]), int(line[1][1]))

            is_recent_cut = (now - self.last_cut_time.get(mc_id, 0.0)) < 1.2
            is_touch = self.is_touching.get(mc_id, False)

            if is_recent_cut:
                line_color = (0, 240, 255)
                thickness = 4
            elif is_touch:
                line_color = (0, 255, 120)
                thickness = 3
            else:
                line_color = (255, 215, 0)
                thickness = 2

            cv2.line(frame, pt1, pt2, line_color, thickness, cv2.LINE_AA)
            cv2.circle(frame, pt1, 5, line_color, -1, cv2.LINE_AA)
            cv2.circle(frame, pt2, 5, line_color, -1, cv2.LINE_AA)

            mid_x = (pt1[0] + pt2[0]) // 2
            mid_y = (pt1[1] + pt2[1]) // 2
            count = self.counts.get(mc_id, 0)
            tag = f"*** {mc_id} +1 CUT! ({count}) ***" if is_recent_cut else f"{mc_id} CUT LINE [{count} CUTS]"

            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            bx1 = mid_x - tw // 2 - 5
            by1 = mid_y - th - 8
            bx2 = mid_x + tw // 2 + 5
            by2 = mid_y - 2

            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (10, 15, 20), -1)
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), line_color, 1)
            text_color = (0, 255, 120) if is_recent_cut else (255, 255, 255)
            cv2.putText(frame, tag, (mid_x - tw // 2, mid_y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 2, cv2.LINE_AA)

        return frame


cut_tracker = CutBoundaryTracker()


if __name__ == "__main__":
    print("Running Cut Boundary Tracker self-checks...")
    test_line = [[100, 200], [300, 200]]
    assert box_touches_line([150, 180, 250, 250], test_line) is True
    assert box_touches_line([10, 10, 50, 50], test_line) is False
    assert box_touches_line([150, 205, 200, 260], test_line, tolerance=6.0) is True
    assert box_touches_line([150, 180, 250, 250], []) is False

    tracker = CutBoundaryTracker(config_path="__test_cfg.json", counts_path="__test_cnt.json", log_path="__test_log.txt")
    tracker.boundaries["MC-002"] = {"channel": 24, "line": test_line}
    box_touch = [100, 190, 300, 210]
    assert tracker.update("MC-002", [box_touch]) is True
    assert tracker.get_count("MC-002") == 1
    assert tracker.update("MC-002", [box_touch]) is False

    for tmp in ("__test_cfg.json", "__test_cnt.json", "__test_log.txt", "__test_cnt.json.lock"):
        if os.path.exists(tmp):
            os.remove(tmp)
    print("All Cut Boundary Tracker self-checks passed successfully!")
