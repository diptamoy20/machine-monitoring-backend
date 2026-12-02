"""
Cut Counter & Boundary Line Action Engine for Factory Cutting Machines (MC-002..MC-006).

Features:
- Loads per-machine cutting boundary lines from `cut_boundaries.json`.
- Detects when a moving machine's YOLO bounding box touches or intersects the line.
- Debounced state machine: counts +1 cut per physical cutting stroke.
- Draws high-visibility SCADA boundary lines and live cut count badges on camera frames.
- Persists counts to `cut_counts.json` and exposes real-time counts for API and UI cards.
"""

import os
import json
import time
import math
from datetime import datetime
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(PROJECT_ROOT, "cut_boundaries.json")
COUNTS_PATH = os.path.join(PROJECT_ROOT, "cut_counts.json")
CUT_LOG_PATH = os.path.join(PROJECT_ROOT, "cut_log.txt")

CUTTING_MACHINES = ["MC-002", "MC-003", "MC-004", "MC-005", "MC-006"]
ACTIVE_TIMEOUT_SECONDS = 120.0

# Blank default boundaries — user manually sets [[x1, y1], [x2, y2]] in cut_boundaries.json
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


def box_touches_line(box: List[float], line: List[List[int]], tolerance: float = 6.0) -> bool:
    """
    Checks if a bounding box [x1, y1, x2, y2] touches or overlaps line segment [[lx1, ly1], [lx2, ly2]].
    Includes a small pixel tolerance margin for reliable edge-touch detection.
    """
    if not line or len(line) < 2:
        return False

    bx1, by1, bx2, by2 = box[:4]
    # Expand box slightly by tolerance
    bx1 -= tolerance
    by1 -= tolerance
    bx2 += tolerance
    by2 += tolerance

    (lx1, ly1), (lx2, ly2) = (line[0][0], line[0][1]), (line[1][0], line[1][1])

    # 1. Check if either endpoint of line is inside the bounding box
    if (bx1 <= lx1 <= bx2 and by1 <= ly1 <= by2) or (bx1 <= lx2 <= bx2 and by1 <= ly2 <= by2):
        return True

    # 2. Check if the line segment intersects any of the 4 bounding box edges
    box_edges = [
        ((bx1, by1), (bx2, by1)),  # Top
        ((bx2, by1), (bx2, by2)),  # Right
        ((bx2, by2), (bx1, by2)),  # Bottom
        ((bx1, by2), (bx1, by1)),  # Left
    ]

    p1, p2 = (lx1, ly1), (lx2, ly2)
    for e1, e2 in box_edges:
        if _segments_intersect(p1, p2, e1, e2):
            return True

    return False


class CutBoundaryTracker:
    """
    Live boundary tracking and cut counter engine.
    Singleton-friendly, hot-reloads boundaries on config change, and debounces cut strokes.
    """

    def __init__(self, config_path: str = CONFIG_PATH, counts_path: str = COUNTS_PATH,
                 log_path: str = CUT_LOG_PATH):
        self.config_path = config_path
        self.counts_path = counts_path
        self.log_path = log_path
        self._last_config_mtime = 0.0
        self._last_counts_mtime = 0.0

        self.boundaries: Dict[str, dict] = {}
        self.counts: Dict[str, int] = {mc: 0 for mc in CUTTING_MACHINES}
        self.last_updated: Dict[str, Optional[str]] = {mc: None for mc in CUTTING_MACHINES}
        self.date_wise_cuts: Dict[str, Dict[str, dict]] = {mc: {} for mc in CUTTING_MACHINES}
        self.is_touching: Dict[str, bool] = {mc: False for mc in CUTTING_MACHINES}
        self.last_cut_time: Dict[str, float] = {mc: 0.0 for mc in CUTTING_MACHINES}
        self.consecutive_clear_frames: Dict[str, int] = {mc: 0 for mc in CUTTING_MACHINES}
        self.last_snapshot_path: Dict[str, Optional[str]] = {mc: None for mc in CUTTING_MACHINES}

        self.cooldown_seconds = 1.5  # Minimum time between cuts to prevent double counting
        self.clear_frame_threshold = 8  # Frames without touch needed to reset touch state

        self._ensure_config_exists()
        self._load_config()
        self._load_counts()

    def _ensure_config_exists(self):
        if not os.path.exists(self.config_path):
            try:
                with open(self.config_path, "w", encoding="utf-8") as f:
                    json.dump(DEFAULT_BOUNDARIES, f, indent=2)
            except Exception as e:
                print(f"[CUT TRACKER] Error creating default config: {e}")

    def _load_config(self):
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

    def _load_counts(self):
        if os.path.exists(self.counts_path):
            try:
                mtime = os.path.getmtime(self.counts_path)
                if mtime != self._last_counts_mtime:
                    with open(self.counts_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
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
                    self._last_counts_mtime = mtime
            except Exception as e:
                print(f"[CUT TRACKER] Error reading {self.counts_path}: {e}")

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
        try:
            payload = {
                mc: {
                    "count": self.counts.get(mc, 0),
                    "last_updated": self.last_updated.get(mc),
                    "date_wise": self.date_wise_cuts.get(mc, {}),
                }
                for mc in CUTTING_MACHINES
            }
            tmp_path = f"{self.counts_path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            os.replace(tmp_path, self.counts_path)
            self._last_counts_mtime = os.path.getmtime(self.counts_path)
        except Exception as e:
            print(f"[CUT TRACKER] Error saving {self.counts_path}: {e}")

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
        Saves an instant visual snapshot if frame is provided.
        Returns True if a new cut event was triggered on this frame.
        """
        if machine_id not in CUTTING_MACHINES:
            return False

        # Hot-reload config if file was modified by user
        self._load_config()

        cfg = self.boundaries.get(machine_id)
        if not cfg or "line" not in cfg:
            return False

        line = cfg["line"]
        now = time.time()

        # Check if any detection box touches or overlaps the line
        touches = any(box_touches_line(box, line) for box in detection_boxes)

        new_cut_triggered = False

        if touches:
            self.consecutive_clear_frames[machine_id] = 0
            # If not previously touching and cooldown has passed -> increment cut!
            if not self.is_touching[machine_id]:
                if (now - self.last_cut_time[machine_id]) >= self.cooldown_seconds:
                    self.counts[machine_id] = self.counts.get(machine_id, 0) + 1
                    self._record_cut_timestamp(machine_id, self.counts[machine_id])
                    self.last_cut_time[machine_id] = now
                    self.is_touching[machine_id] = True
                    new_cut_triggered = True
                    self.save_counts()

                    # Instant Cut Snapshot
                    snap_filename = ""
                    if frame is not None:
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
                    print(f"[CUT COUNTER] {machine_id} CUT #{self.counts[machine_id]} DETECTED! {snap_filename}")
                else:
                    self.is_touching[machine_id] = True
        else:
            # Increment clear frame counter and reset touch state once clear
            self.consecutive_clear_frames[machine_id] += 1
            if self.consecutive_clear_frames[machine_id] >= self.clear_frame_threshold:
                self.is_touching[machine_id] = False

        return new_cut_triggered

    def draw_overlay(self, frame: np.ndarray, channel: int or str) -> np.ndarray:
        """
        Draws active boundary lines, glowing endpoints, and cut counter badges on the camera feed.
        """
        self._load_config()
        now = time.time()

        # Normalize channel to integer (e.g., 'channel_23' -> 23)
        ch_num = int(str(channel).replace("channel_", "")) if "channel_" in str(channel) else int(channel)

        for mc_id, cfg in self.boundaries.items():
            if mc_id not in CUTTING_MACHINES:
                continue

            cfg_ch = cfg.get("channel", 23)
            cfg_ch_num = int(str(cfg_ch).replace("channel_", "")) if "channel_" in str(cfg_ch) else int(cfg_ch)
            if cfg_ch_num != ch_num:
                continue

            line = cfg.get("line")
            if not line or len(line) < 2:
                continue

            pt1 = (int(line[0][0]), int(line[0][1]))
            pt2 = (int(line[1][0]), int(line[1][1]))

            # Check if this machine cut within the last 1.2s for visual cut flash
            is_recent_cut = (now - self.last_cut_time.get(mc_id, 0.0)) < 1.2
            is_touch = self.is_touching.get(mc_id, False)

            if is_recent_cut:
                # Flashing bright gold/cyan on cut detection
                line_color = (0, 240, 255)
                thickness = 4
            elif is_touch:
                # Touching boundary line
                line_color = (0, 255, 120)
                thickness = 3
            else:
                # Normal live boundary line (Neon Cyan)
                line_color = (255, 215, 0)  # BGR: Cyan-gold
                thickness = 2

            # 1. Draw boundary line
            cv2.line(frame, pt1, pt2, line_color, thickness, cv2.LINE_AA)

            # 2. Glowing endpoints
            cv2.circle(frame, pt1, 5, line_color, -1, cv2.LINE_AA)
            cv2.circle(frame, pt2, 5, line_color, -1, cv2.LINE_AA)

            # 3. Cut Badge at midpoint
            mid_x = (pt1[0] + pt2[0]) // 2
            mid_y = (pt1[1] + pt2[1]) // 2

            count = self.counts.get(mc_id, 0)
            tag = f"{mc_id} CUT LINE [{count} CUTS]"
            if is_recent_cut:
                tag = f"*** {mc_id} +1 CUT! ({count}) ***"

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


# Global singleton tracker
cut_tracker = CutBoundaryTracker()


# Self-test block
if __name__ == "__main__":
    print("Running Cut Boundary Tracker self-checks...")
    test_line = [[100, 200], [300, 200]]

    # Case 1: Overlapping box
    assert box_touches_line([150, 180, 250, 250], test_line) is True, "Box covering line must touch"
    # Case 2: Distant box
    assert box_touches_line([10, 10, 50, 50], test_line) is False, "Distant box must not touch"
    # Case 3: Box touching edge within tolerance
    assert box_touches_line([150, 205, 200, 260], test_line, tolerance=6.0) is True, "Box touching edge must touch"
    # Case 4: Empty line must never touch
    assert box_touches_line([150, 180, 250, 250], []) is False, "Empty line must not touch"

    # Test tracker update logic with an in-memory tracker
    tracker = CutBoundaryTracker(config_path="__test_cfg.json", counts_path="__test_cnt.json", log_path="__test_log.txt")
    tracker.boundaries["MC-002"] = {"channel": 24, "line": test_line}
    box_touch = [100, 190, 300, 210]
    triggered = tracker.update("MC-002", [box_touch])
    assert triggered is True, "First touch must trigger cut"
    assert tracker.get_count("MC-002") == 1, "Count must increment to 1"

    # Immediate second frame while still touching must NOT trigger another cut (debounce)
    triggered_again = tracker.update("MC-002", [box_touch])
    assert triggered_again is False, "Same stroke must not double count"

    for tmp in ("__test_cfg.json", "__test_cnt.json", "__test_log.txt"):
        if os.path.exists(tmp):
            os.remove(tmp)
    print("All Cut Boundary Tracker self-checks passed successfully!")

