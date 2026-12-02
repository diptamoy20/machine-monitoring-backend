"""
Camera 3 machine motion detector.

Replaces the old MOG2/background-subtraction detector with a machine-focused
pixel-change detector:

    frame-to-frame change
            +
    longer-gap change
            +
    hard-pixel / edge / colour filtering
            +
    noise cleanup
            +
    temporal confirmation
            -> RUNNING / STOPPED

The existing project interfaces are preserved:
- RtspStreamReader
- BackendStatusClient
- CameraHealthLogger
- Circular/continuous video recorder
- polygon_config.json
- machine_utilization_log.json

Normal production run:
    python detection/motion_detector.py

One-time ROI setup from captured_frames/frame_00000.jpg, then start the
actual Camera 3 RTSP stream:
    python detection/motion_detector.py --setup-roi

Offline video test using the saved Cam 3 ROI:
    python detection/motion_detector.py --test-video "video.mp4"
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
import threading
from collections import deque
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    from .rtsp_reader import RtspStreamReader
    from .camera_health_logger import camera_health_logger
    from .video_recorder import (
        CircularFrameBuffer,
        continuous_video_recorder,
        event_video_recorder,
    )
except ImportError:
    from rtsp_reader import RtspStreamReader
    from camera_health_logger import camera_health_logger
    from video_recorder import (
        CircularFrameBuffer,
        continuous_video_recorder,
        event_video_recorder,
    )

try:
    from ml_core.api_client.status_client import backend_client
except ImportError:
    import sys as _sys
    _proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _proj_root not in _sys.path:
        _sys.path.insert(0, _proj_root)
    from ml_core.api_client.status_client import backend_client

try:
    from ml_core.camera_config import (
        DEFAULT_RTSP_URL,
        CAMERA_3_URL,
        get_camera_url,
    )
except ImportError:
    from camera_config import (
        DEFAULT_RTSP_URL,
        CAMERA_3_URL,
        get_camera_url,
    )


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

DETECTION_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(DETECTION_DIR)

POLYGON_CONFIG_FILE = os.path.join(
    PROJECT_DIR,
    "polygon_config.json",
)
UTILIZATION_LOG_FILE = os.path.join(
    PROJECT_DIR,
    "machine_utilization_log.json",
)
CAPTURED_FRAMES_DIR = os.path.join(
    PROJECT_DIR,
    "captured_frames",
)

CAMERA_ID = "camera3_channel_25"
WINDOW_NAME = CAMERA_ID
DEFAULT_MACHINE_NAME = "Flat_Machine_1"

WINDOW_24H_SECONDS = 86400
EVALUATION_INTERVAL_SECONDS = 10

# ---------------------------------------------------------------------------
# Motion algorithm tuning
# ---------------------------------------------------------------------------

# Compare the current frame to N frames before it. At ~30 FPS, 4 frames is
# about 133 ms and helps pick up slower movement without adding much latency.
LONG_GAP = 4

# Small blur removes compression/noise, not the machine's larger edges.
BLUR_KERNEL = 5

# Combined intensity + colour change threshold.
DIFF_THRESHOLD = 12.0

# "Hard pixel" rules. A pixel must have useful visual structure as well as
# actual frame-to-frame change before it counts as motion.
GRADIENT_THRESHOLD = 35.0
SATURATION_THRESHOLD = 55.0
LOCAL_CONTRAST_THRESHOLD = 5.0

# Morphology removes isolated noise and joins nearby changed pixels.
MORPH_OPEN_KERNEL = 3
MORPH_CLOSE_KERNEL = 7
MIN_COMPONENT_AREA = 25

# These are MOTION RATIOS (0.0 .. 1.0), calculated only inside the ROI.
SHORT_MOVING_THRESHOLD = 0.045
LONG_MOVING_THRESHOLD = 0.025
SHORT_STATIC_THRESHOLD = 0.015
LONG_STATIC_THRESHOLD = 0.015

# Require several consecutive decisions before a state transition. This is
# what stops one noisy frame/person/compression glitch from flipping status.
MOVING_CONFIRM_FRAMES = 2
STATIC_CONFIRM_FRAMES = 6

# Optical flow is only used to give a rough movement direction in the HUD.
FLOW_MAG_THRESHOLD = 0.35
MIN_FLOW_PIXELS = 30

# The actual analysis mask is eroded slightly so the polygon edge itself does
# not become a motion source.
ROI_EDGE_EROSION = 2

# Live display options.
SHOW_MOTION_MASK = True
SHOW_MOTION_VALUES = True

# When the saved polygon has no recorded source resolution, keep its pixel
# coordinates. New ROI selections save the reference resolution automatically.
ROI_ASPECT_TOLERANCE = 0.02

Point = Tuple[int, int]


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def safe_json_load(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        print(f"[Cam3Motion] Could not read {path}: {exc}")
        return {}


def safe_json_save(path: str, data: dict) -> bool:
    temp = f"{path}.tmp"
    try:
        with open(temp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(temp, path)
        return True
    except Exception as exc:
        print(f"[Cam3Motion] Could not write {path}: {exc}")
        try:
            if os.path.exists(temp):
                os.remove(temp)
        except OSError:
            pass
        return False


def format_seconds(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    return f"{hours:02d}h {minutes:02d}m {secs:02d}s"


def find_first_reference_frame() -> Optional[str]:
    if not os.path.isdir(CAPTURED_FRAMES_DIR):
        return None

    candidates = []
    for name in os.listdir(CAPTURED_FRAMES_DIR):
        if name.lower().endswith((".jpg", ".jpeg", ".png")):
            candidates.append(name)

    if not candidates:
        return None

    candidates.sort()
    return os.path.join(CAPTURED_FRAMES_DIR, candidates[0])


def normalize_points(
    points: Sequence[Point],
    width: int,
    height: int,
) -> List[List[float]]:
    safe_w = max(1, width)
    safe_h = max(1, height)
    return [
        [float(x) / safe_w, float(y) / safe_h]
        for x, y in points
    ]


def denormalize_points(
    normalized_points: Sequence[Sequence[float]],
    width: int,
    height: int,
) -> List[Point]:
    result: List[Point] = []
    for point in normalized_points:
        if len(point) < 2:
            continue
        x = int(round(float(point[0]) * width))
        y = int(round(float(point[1]) * height))
        result.append((x, y))
    return result


def scale_points(
    points: Sequence[Point],
    old_width: int,
    old_height: int,
    new_width: int,
    new_height: int,
) -> List[Point]:
    if old_width <= 0 or old_height <= 0:
        return list(points)

    sx = new_width / old_width
    sy = new_height / old_height
    return [
        (int(round(x * sx)), int(round(y * sy)))
        for x, y in points
    ]


# ---------------------------------------------------------------------------
# Polygon ROI selection
# ---------------------------------------------------------------------------

class PolygonSelector:
    """Simple click-to-create polygon selector for one Camera 3 machine."""

    def __init__(self, frame: np.ndarray, title: str = "Cam3 - Select Machine ROI"):
        self.original = frame.copy()
        self.display = frame.copy()
        self.title = title
        self.points: List[Point] = []
        self.drag_index: Optional[int] = None
        self._cancelled = False

    def _mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            # If the click is close to an existing point, start dragging it.
            for i, (px, py) in enumerate(self.points):
                if math.hypot(px - x, py - y) <= 12:
                    self.drag_index = i
                    return

            self.points.append((x, y))
            self._redraw()

        elif event == cv2.EVENT_MOUSEMOVE and self.drag_index is not None:
            self.points[self.drag_index] = (x, y)
            self._redraw()

        elif event == cv2.EVENT_LBUTTONUP:
            self.drag_index = None

    def _redraw(self):
        self.display = self.original.copy()

        if len(self.points) >= 2:
            cv2.polylines(
                self.display,
                [np.asarray(self.points, dtype=np.int32)],
                False,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        for index, point in enumerate(self.points):
            cv2.circle(
                self.display,
                point,
                5,
                (0, 0, 255),
                -1,
            )
            cv2.putText(
                self.display,
                str(index + 1),
                (point[0] + 7, point[1] - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

        if len(self.points) >= 3:
            overlay = self.display.copy()
            cv2.fillPoly(
                overlay,
                [np.asarray(self.points, dtype=np.int32)],
                (0, 255, 0),
            )
            self.display = cv2.addWeighted(
                overlay,
                0.15,
                self.display,
                0.85,
                0,
            )
            cv2.polylines(
                self.display,
                [np.asarray(self.points, dtype=np.int32)],
                True,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        instructions = "Click points | Drag point to adjust | Enter=finish | R=reset | Backspace=undo | Q=quit"
        cv2.rectangle(
            self.display,
            (0, 0),
            (min(self.display.shape[1], 1050), 34),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            self.display,
            instructions,
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    def run(self) -> Optional[List[Point]]:
        cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.title, self._mouse)
        self._redraw()

        print("[Cam3Motion] Polygon ROI setup:")
        print("  Left click = add point")
        print("  Drag point = move point")
        print("  Enter = finish")
        print("  Backspace/U = undo")
        print("  R = reset")
        print("  Q = cancel")

        while True:
            cv2.imshow(self.title, self.display)
            key = cv2.waitKey(1) & 0xFF

            if key == 13:  # Enter
                if len(self.points) >= 3:
                    break
                print("[Cam3Motion] Need at least 3 points.")

            elif key in (8, ord("u"), 127):
                if self.points:
                    self.points.pop()
                    self._redraw()

            elif key == ord("r"):
                self.points = []
                self._redraw()

            elif key == ord("q"):
                self._cancelled = True
                break

        cv2.destroyWindow(self.title)

        if self._cancelled or len(self.points) < 3:
            return None

        return list(self.points)


# ---------------------------------------------------------------------------
# Motion algorithm
# ---------------------------------------------------------------------------


def get_hard_pixel_mask(gray: np.ndarray, bgr: np.ndarray) -> np.ndarray:
    """Return pixels containing useful hard edges/colour/texture."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gx, gy)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]

    gray_float = gray.astype(np.float32)
    local_blur = cv2.GaussianBlur(gray_float, (21, 21), 0)
    local_contrast = np.abs(gray_float - local_blur)

    hard = (
        (gradient >= GRADIENT_THRESHOLD)
        | (saturation >= SATURATION_THRESHOLD)
        | (local_contrast >= LOCAL_CONTRAST_THRESHOLD)
    )

    return hard.astype(np.uint8)


def clean_motion_mask(mask: np.ndarray) -> np.ndarray:
    mask_u8 = (mask.astype(np.uint8) * 255)

    open_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (MORPH_OPEN_KERNEL, MORPH_OPEN_KERNEL),
    )
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (MORPH_CLOSE_KERNEL, MORPH_CLOSE_KERNEL),
    )

    mask_u8 = cv2.morphologyEx(
        mask_u8,
        cv2.MORPH_OPEN,
        open_kernel,
    )
    mask_u8 = cv2.morphologyEx(
        mask_u8,
        cv2.MORPH_CLOSE,
        close_kernel,
    )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_u8,
        8,
    )

    cleaned = np.zeros_like(mask_u8)
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area >= MIN_COMPONENT_AREA:
            cleaned[labels == label] = 255

    return cleaned


def calculate_motion_between_frames(
    prev_bgr: np.ndarray,
    curr_bgr: np.ndarray,
    analysis_mask: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """
    Calculate motion using:
      1) short-term pixel difference
      2) colour difference
      3) hard-pixel filter
      4) connected-component cleanup

    Motion ratio is calculated against ROI pixels only, not against the full
    camera frame. That is important for a small Camera 3 ROI.
    """
    if prev_bgr.shape != curr_bgr.shape:
        curr_bgr = cv2.resize(
            curr_bgr,
            (prev_bgr.shape[1], prev_bgr.shape[0]),
            interpolation=cv2.INTER_AREA,
        )

    prev_gray = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)

    prev_gray = cv2.GaussianBlur(
        prev_gray,
        (BLUR_KERNEL, BLUR_KERNEL),
        0,
    )
    curr_gray = cv2.GaussianBlur(
        curr_gray,
        (BLUR_KERNEL, BLUR_KERNEL),
        0,
    )

    gray_diff = cv2.absdiff(
        prev_gray,
        curr_gray,
    ).astype(np.float32)

    prev_lab = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2LAB)
    curr_lab = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2LAB)
    colour_diff = cv2.absdiff(
        prev_lab,
        curr_lab,
    ).mean(axis=2).astype(np.float32)

    change = (
        0.70 * gray_diff
        + 0.30 * colour_diff
    )

    hard_mask = get_hard_pixel_mask(
        curr_gray,
        curr_bgr,
    )

    changed = (
        change >= DIFF_THRESHOLD
    ).astype(np.uint8)

    motion = changed * hard_mask

    if analysis_mask is not None:
        motion = cv2.bitwise_and(
            motion,
            motion,
            mask=analysis_mask,
        )

    motion = clean_motion_mask(motion)

    if analysis_mask is not None:
        motion = cv2.bitwise_and(
            motion,
            motion,
            mask=analysis_mask,
        )
        roi_pixels = max(1, cv2.countNonZero(analysis_mask))
    else:
        roi_pixels = motion.shape[0] * motion.shape[1]

    motion_pixels = int(cv2.countNonZero(motion))
    ratio = motion_pixels / float(roi_pixels)

    motion_bool = motion > 0
    if np.any(motion_bool):
        strength = float(np.mean(change[motion_bool]))
    else:
        strength = 0.0

    return {
        "motion_mask": motion,
        "ratio": float(ratio),
        "strength": strength,
        "prev_gray": prev_gray,
        "curr_gray": curr_gray,
    }


def calculate_direction(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    motion_mask: np.ndarray,
) -> str:
    try:
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray,
            curr_gray,
            None,
            0.5,
            3,
            15,
            3,
            5,
            1.2,
            0,
        )
    except cv2.error:
        return "-"

    fx = flow[:, :, 0]
    fy = flow[:, :, 1]
    magnitude = np.sqrt(fx * fx + fy * fy)

    valid = (
        (motion_mask > 0)
        & (magnitude >= FLOW_MAG_THRESHOLD)
    )

    if int(np.count_nonzero(valid)) < MIN_FLOW_PIXELS:
        return "-"

    dx = float(np.median(fx[valid]))
    dy = float(np.median(fy[valid]))

    if abs(dx) >= abs(dy):
        if dx > 0.15:
            return "RIGHT"
        if dx < -0.15:
            return "LEFT"
    else:
        if dy > 0.15:
            return "DOWN"
        if dy < -0.15:
            return "UP"

    return "-"


# ---------------------------------------------------------------------------
# Main Camera 3 detector
# ---------------------------------------------------------------------------

class MultiMachineMotionDetector:
    """Camera 3 detector preserving the project's existing interfaces."""

    def __init__(
        self,
        rtsp_url: str = DEFAULT_RTSP_URL,
        default_threshold: float = 1000,
        diff_threshold: float = DIFF_THRESHOLD,
        eval_interval: float = EVALUATION_INTERVAL_SECONDS,
        window_name: str = WINDOW_NAME,
    ):
        self.rtsp_url = rtsp_url or CAMERA_3_URL
        self.default_threshold = default_threshold  # kept for config compatibility
        self.diff_threshold = float(diff_threshold)
        self.eval_interval = float(eval_interval)
        self.window_name = window_name

        self.machines: Dict[str, dict] = {}
        self.reader: Optional[RtspStreamReader] = None

        self.frame_buffer = CircularFrameBuffer(maxlen=450)
        self.last_eval_time = time.time()
        self.last_frame_time = time.time()

        # Drawing/editing state.
        self.drawing_points: List[Point] = []
        self.active_drawing_name = DEFAULT_MACHINE_NAME
        self.current_hover_pos: Optional[Point] = None
        self.dragged_vertex = None

        self.show_motion_mask = SHOW_MOTION_MASK
        self.show_motion_values = SHOW_MOTION_VALUES
        self.enable_direction = True

        # Used for a deliberate offline -> live workflow.
        self.reference_width: Optional[int] = None
        self.reference_height: Optional[int] = None
        self._roi_aspect_warning_shown = False

        self._load_polygon_config()
        self._load_existing_utilization_log()

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    def _load_polygon_config(self):
        data = safe_json_load(POLYGON_CONFIG_FILE)
        if not data:
            return

        reference = data.get("reference_resolution", {})
        self.reference_width = reference.get("width")
        self.reference_height = reference.get("height")

        machines_data = data.get("machines", {})
        for name, info in machines_data.items():
            points = [
                (int(p[0]), int(p[1]))
                for p in info.get("polygon_points", [])
                if isinstance(p, (list, tuple)) and len(p) >= 2
            ]

            if len(points) < 3:
                continue

            self.machines[name] = self._new_machine_state(
                points,
                info,
            )

        self.active_drawing_name = self._get_next_machine_name()
        print(
            f"[{self.window_name}] Loaded {len(self.machines)} Cam3 ROI(s) "
            f"from {POLYGON_CONFIG_FILE}"
        )

    @staticmethod
    def _new_machine_state(
        points: Sequence[Point],
        config: Optional[dict] = None,
    ) -> dict:
        config = config or {}
        return {
            "points": list(points),
            # Kept for backward compatibility with the old JSON schema.
            "threshold": config.get("motion_threshold", 1000),
            "current_status": "inactive_machine",
            "last_motion_pixels": 0,
            "last_motion_ratio": 0.0,
            "last_motion_strength": 0.0,
            "last_direction": "STATIONARY",
            "motion_mask": None,
            "motion_history": deque(maxlen=60),
            "frame_motion_history": deque(maxlen=60),
            "history_24h": [],
            "last_checked": datetime.now().isoformat(timespec="seconds"),
            "moving_confirm_count": 0,
            "static_confirm_count": 0,
            "initial_snapshot_sent": False,
        }

    def _get_next_machine_name(self) -> str:
        count = 1
        while f"Flat_Machine_{count}" in self.machines:
            count += 1
        return f"Flat_Machine_{count}"

    def _load_existing_utilization_log(self):
        data = safe_json_load(UTILIZATION_LOG_FILE)
        if not data:
            return

        cutoff = time.time() - WINDOW_24H_SECONDS
        for name, info in data.get("machines", {}).items():
            if name not in self.machines:
                continue

            status = info.get("current_status")
            if status in ("active_machine", "inactive_machine"):
                self.machines[name]["current_status"] = status

            events = info.get("recent_events", [])
            for event in events:
                ts = event.get("timestamp")
                ev_status = event.get("status")
                if not ts or not ev_status:
                    continue
                try:
                    epoch = datetime.fromisoformat(ts).timestamp()
                except ValueError:
                    continue
                if epoch >= cutoff:
                    self.machines[name]["history_24h"].append({
                        "epoch": epoch,
                        "status": ev_status,
                    })

    def save_polygon_config(self, reference_width=None, reference_height=None):
        if reference_width:
            self.reference_width = int(reference_width)
        if reference_height:
            self.reference_height = int(reference_height)

        machines_data = {}
        for name, info in self.machines.items():
            machines_data[name] = {
                "polygon_points": [
                    [int(x), int(y)]
                    for x, y in info["points"]
                ],
                # Legacy field retained for compatibility.
                "motion_threshold": info.get("threshold", self.default_threshold),
            }

        output = {
            "reference_resolution": {
                "width": self.reference_width,
                "height": self.reference_height,
            },
            "diff_threshold": self.diff_threshold,
            "motion_algorithm": {
                "short_moving_threshold": SHORT_MOVING_THRESHOLD,
                "long_moving_threshold": LONG_MOVING_THRESHOLD,
                "short_static_threshold": SHORT_STATIC_THRESHOLD,
                "long_static_threshold": LONG_STATIC_THRESHOLD,
                "long_gap_frames": LONG_GAP,
                "gradient_threshold": GRADIENT_THRESHOLD,
                "saturation_threshold": SATURATION_THRESHOLD,
                "local_contrast_threshold": LOCAL_CONTRAST_THRESHOLD,
            },
            "total_machines": len(machines_data),
            "machines": machines_data,
        }

        if safe_json_save(POLYGON_CONFIG_FILE, output):
            print(
                f"[{self.window_name}] Saved {len(machines_data)} ROI(s) "
                f"to {POLYGON_CONFIG_FILE}"
            )

    def configure_roi_from_reference_frame(self, reference_path: str) -> bool:
        frame = cv2.imread(reference_path)
        if frame is None:
            print(f"[Cam3Motion] Could not read reference frame: {reference_path}")
            return False

        points = PolygonSelector(frame).run()
        if points is None:
            print("[Cam3Motion] ROI setup cancelled.")
            return False

        # Camera 3 currently uses one ROI, so update the existing first machine
        # or create the expected name if none exists.
        if self.machines:
            name = next(iter(self.machines.keys()))
            old = self.machines[name]
            state = self._new_machine_state(points)
            state["current_status"] = old.get(
                "current_status",
                "inactive_machine",
            )
            state["history_24h"] = old.get("history_24h", [])
            self.machines[name] = state
        else:
            self.machines[DEFAULT_MACHINE_NAME] = self._new_machine_state(points)

        self.save_polygon_config(
            reference_width=frame.shape[1],
            reference_height=frame.shape[0],
        )
        print(f"[Cam3Motion] ROI saved for reference resolution {frame.shape[1]}x{frame.shape[0]}")
        return True

    # ------------------------------------------------------------------
    # ROI helpers / drawing
    # ------------------------------------------------------------------

    def _scaled_points_for_frame(self, points: Sequence[Point], width: int, height: int) -> List[Point]:
        # Resolution-only changes can safely scale a polygon only when the
        # camera framing/aspect ratio is effectively the same. A different
        # crop/FOV can put the machine in a completely different place even
        # when the source resolution changes predictably, so do not blindly
        # normalize such views.
        if (
            self.reference_width
            and self.reference_height
            and self.reference_width > 0
            and self.reference_height > 0
        ):
            ref_aspect = self.reference_width / float(self.reference_height)
            frame_aspect = width / float(max(1, height))
            aspect_delta = abs(frame_aspect - ref_aspect) / max(ref_aspect, 1e-9)

            if aspect_delta <= ROI_ASPECT_TOLERANCE:
                if (
                    self.reference_width != width
                    or self.reference_height != height
                ):
                    return scale_points(
                        points,
                        self.reference_width,
                        self.reference_height,
                        width,
                        height,
                    )
            elif not self._roi_aspect_warning_shown:
                print(
                    f"[{self.window_name}] ROI reference aspect {ref_aspect:.3f} "
                    f"does not match frame aspect {frame_aspect:.3f}. "
                    "Keeping saved pixel coordinates; redraw the ROI on the new camera view if needed."
                )
                self._roi_aspect_warning_shown = True

        return list(points)

    def _roi_masks(self, points: Sequence[Point], width: int, height: int):
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(
            mask,
            [np.asarray(points, dtype=np.int32)],
            255,
        )

        analysis_mask = mask.copy()
        if ROI_EDGE_EROSION > 0:
            kernel_size = (ROI_EDGE_EROSION * 2) + 1
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (kernel_size, kernel_size),
            )
            eroded = cv2.erode(mask, kernel, iterations=1)
            if cv2.countNonZero(eroded) > 0:
                analysis_mask = eroded

        return mask, analysis_mask

    def _mouse_callback(self, event, x, y, flags, param):
        self.current_hover_pos = (x, y)

        if event == cv2.EVENT_LBUTTONDOWN:
            # Drag a visible point if close enough.
            for name, info in self.machines.items():
                for index, point in enumerate(info["points"]):
                    if math.hypot(point[0] - x, point[1] - y) <= 15:
                        self.dragged_vertex = (name, index)
                        return

            for index, point in enumerate(self.drawing_points):
                if math.hypot(point[0] - x, point[1] - y) <= 15:
                    self.dragged_vertex = ("drawing", index)
                    return

            self.drawing_points.append((x, y))
            print(
                f"[{self.active_drawing_name}] Point {len(self.drawing_points)} = ({x}, {y})"
            )

        elif event == cv2.EVENT_MOUSEMOVE and self.dragged_vertex is not None:
            name, index = self.dragged_vertex
            if name == "drawing":
                self.drawing_points[index] = (x, y)
            elif name in self.machines:
                self.machines[name]["points"][index] = (x, y)

        elif event == cv2.EVENT_LBUTTONUP and self.dragged_vertex is not None:
            self.dragged_vertex = None
            self.save_polygon_config()

        elif event == cv2.EVENT_RBUTTONDOWN:
            self.finish_current_machine()

    def finish_current_machine(self):
        if len(self.drawing_points) < 3:
            print("[Cam3Motion] Need at least 3 ROI points.")
            return

        name = self.active_drawing_name
        self.machines[name] = self._new_machine_state(self.drawing_points)
        self.drawing_points = []
        self.active_drawing_name = self._get_next_machine_name()
        self.save_polygon_config()
        print(f"[{self.window_name}] Saved ROI '{name}'.")

    # ------------------------------------------------------------------
    # Core processing
    # ------------------------------------------------------------------

    def _machine_crop_and_masks(self, frame: np.ndarray, info: dict):
        h, w = frame.shape[:2]
        points = self._scaled_points_for_frame(info["points"], w, h)
        x, y, rw, rh = cv2.boundingRect(np.asarray(points, dtype=np.int32))

        x = max(0, min(x, w - 1))
        y = max(0, min(y, h - 1))
        rw = min(rw, w - x)
        rh = min(rh, h - y)

        if rw <= 1 or rh <= 1:
            return None

        crop = frame[y:y + rh, x:x + rw].copy()

        local_points = [
            (px - x, py - y)
            for px, py in points
        ]

        full_mask, analysis_mask = self._roi_masks(
            local_points,
            rw,
            rh,
        )

        return crop, full_mask, analysis_mask, (x, y, rw, rh), points

    def _update_machine(self, name: str, info: dict, frame: np.ndarray):
        prepared = self._machine_crop_and_masks(frame, info)
        if prepared is None:
            return None

        crop, _, analysis_mask, rect, display_points = prepared

        history: deque = info.setdefault(
            "frame_history",
            deque(maxlen=LONG_GAP + 1),
        )
        history.append(crop)

        if len(history) < 2:
            return {
                "short_ratio": 0.0,
                "long_ratio": 0.0,
                "strength": 0.0,
                "direction": "-",
                "motion_mask": None,
                "display_points": display_points,
                "rect": rect,
            }

        short = calculate_motion_between_frames(
            history[-2],
            history[-1],
            analysis_mask,
        )

        long_ratio = 0.0
        if len(history) == LONG_GAP + 1:
            long = calculate_motion_between_frames(
                history[0],
                history[-1],
                analysis_mask,
            )
            long_ratio = float(long["ratio"])

        short_ratio = float(short["ratio"])
        strength = float(short["strength"])
        motion_mask = short["motion_mask"]

        moving_evidence = (
            short_ratio >= SHORT_MOVING_THRESHOLD
            or long_ratio >= LONG_MOVING_THRESHOLD
        )

        static_evidence = (
            short_ratio <= SHORT_STATIC_THRESHOLD
            and long_ratio <= LONG_STATIC_THRESHOLD
        )

        old_status = info.get("current_status", "inactive_machine")
        status = old_status

        if old_status != "active_machine":
            if moving_evidence:
                info["moving_confirm_count"] += 1
            else:
                info["moving_confirm_count"] = 0

            if info["moving_confirm_count"] >= MOVING_CONFIRM_FRAMES:
                status = "active_machine"
                info["static_confirm_count"] = 0

        if old_status == "active_machine":
            if static_evidence:
                info["static_confirm_count"] += 1
            else:
                info["static_confirm_count"] = 0

            if info["static_confirm_count"] >= STATIC_CONFIRM_FRAMES:
                status = "inactive_machine"
                info["moving_confirm_count"] = 0

        info["current_status"] = status
        info["last_motion_ratio"] = round(short_ratio * 100.0, 4)
        info["last_short_ratio"] = short_ratio
        info["last_long_ratio"] = long_ratio
        info["last_motion_strength"] = round(strength, 4)
        info["last_motion_pixels"] = int(cv2.countNonZero(motion_mask)) if motion_mask is not None else 0
        info["motion_mask"] = motion_mask
        info["frame_motion_history"].append(info["last_motion_pixels"])
        info["motion_history"].append(short_ratio)

        if self.enable_direction and motion_mask is not None and moving_evidence:
            direction = calculate_direction(
                short["prev_gray"],
                short["curr_gray"],
                motion_mask,
            )
        else:
            direction = "STATIONARY"

        info["last_direction"] = direction
        info["last_rect"] = rect
        info["last_display_points"] = display_points

        return {
            "short_ratio": short_ratio,
            "long_ratio": long_ratio,
            "strength": strength,
            "direction": direction,
            "motion_mask": motion_mask,
            "display_points": display_points,
            "rect": rect,
            "changed": old_status != status,
        }

    def process_frame(self, frame: Optional[np.ndarray], display_frame: Optional[np.ndarray] = None):
        """Process one live frame and keep existing backend/recorder behavior."""
        if frame is None:
            for name, info in self.machines.items():
                previous = info.get("current_status", "inactive_machine")
                info["current_status"] = "inactive_machine"
                info["motion_mask"] = None
                if previous != "inactive_machine":
                    backend_client.send_status_update(
                        machine_name=name,
                        status="inactive_machine",
                        displacement_meters=0.0,
                        direction="STATIONARY",
                        camera_name=self.window_name,
                        notes="Camera 3 stream offline/retrying",
                        force=True,
                    )
            self._maybe_evaluate()
            return display_frame

        # The frame used by the recorder should contain the current analysis
        # overlays, not the old MOG2 mask.
        annotated = frame.copy()

        transition_payloads = []

        for name, info in self.machines.items():
            result = self._update_machine(name, info, frame)
            if result is None:
                continue

            if result.get("changed"):
                status = info["current_status"]
                transition_payloads.append((name, info, status, result))

        annotated = self.draw_overlays(
            frame,
            per_machine_results={
                name: {
                    "motion_mask": info.get("motion_mask"),
                    **self._last_result_for_machine(info),
                }
                for name, info in self.machines.items()
            },
        )

        self.frame_buffer.append(annotated)

        # Immediate backend updates only on stable status transitions and the
        # first available snapshot. BackendClient itself also throttles
        # heartbeats.
        for name, info, status, result in transition_payloads:
            backend_client.send_status_update(
                machine_name=name,
                status=status,
                displacement_meters=0.0,
                direction=info.get("last_direction", "STATIONARY"),
                camera_name=self.window_name,
                notes=(
                    f"Cam3 hard-pixel motion | "
                    f"short={result['short_ratio']:.4f} | "
                    f"long={result['long_ratio']:.4f} | "
                    f"strength={result['strength']:.2f}"
                ),
                force=True,
                frame=annotated,
                polygon_points=info.get("points"),
            )
            try:
                event_video_recorder.trigger_recording(
                    machine_name=name,
                    status="RUNNING" if status.lower() in ["running", "active", "active_machine"] else "STOPPED",
                    pre_buffer_frames=self.frame_buffer.get_snapshot(),
                    stream_reader=self.reader,
                    camera_name=self.window_name,
                    fps=15.0,
                    polygon_points=info.get("points")
                )
            except Exception:
                pass
            info["initial_snapshot_sent"] = True

        # Startup snapshot without waiting for the first transition.
        for name, info in self.machines.items():
            if not info.get("initial_snapshot_sent"):
                result = self._last_result_for_machine(info)
                backend_client.send_status_update(
                    machine_name=name,
                    status=info.get("current_status", "inactive_machine"),
                    displacement_meters=0.0,
                    direction=info.get("last_direction", "STATIONARY"),
                    camera_name=self.window_name,
                    notes=(
                        f"Cam3 initial state | "
                        f"motion={result.get('short_ratio', 0.0):.4f}"
                    ),
                    force=True,
                    frame=annotated,
                    polygon_points=info.get("points"),
                )
                info["initial_snapshot_sent"] = True

        # Preserve existing Camera 3 continuous video behavior.
        continuous_video_recorder.check_and_record(
            camera_name=self.window_name,
            machine_names=self.machines.keys(),
            frame_buffer=self.frame_buffer,
            fps=15.0,
        )

        self._maybe_evaluate()
        return annotated

    @staticmethod
    def _last_result_for_machine(info: dict) -> dict:
        return {
            "short_ratio": float(info.get("last_short_ratio", info.get("last_motion_ratio", 0.0) / 100.0)),
            "long_ratio": float(info.get("last_long_ratio", 0.0)),
            "strength": float(info.get("last_motion_strength", 0.0)),
            "direction": info.get("last_direction", "STATIONARY"),
        }

    def _maybe_evaluate(self):
        now = time.time()
        if now - self.last_eval_time >= self.eval_interval:
            self.evaluate_and_log_utilization()
            self.last_eval_time = now

    # ------------------------------------------------------------------
    # Utilization logging
    # ------------------------------------------------------------------

    def evaluate_and_log_utilization(self):
        now_epoch = time.time()
        now_iso = datetime.now().isoformat(timespec="seconds")
        cutoff = now_epoch - WINDOW_24H_SECONDS

        output = {
            "last_updated": now_iso,
            "tracking_period": "24_hours",
            "eval_interval_seconds": self.eval_interval,
            "motion_algorithm": "hard_pixel_frame_difference",
            "summary": {
                "total_machines": len(self.machines),
                "active_machines": 0,
                "inactive_machines": 0,
            },
            "machines": {},
        }

        for name, info in self.machines.items():
            status = info.get("current_status", "inactive_machine")
            info["last_checked"] = now_iso

            history = info.get("history_24h", [])
            if not history or history[-1]["status"] != status:
                history.append({
                    "epoch": now_epoch,
                    "status": status,
                })

            history = [
                ev for ev in history
                if ev.get("epoch", 0) >= cutoff
            ]
            info["history_24h"] = history

            metrics = self._calculate_24h_utilization(name, now_epoch)
            recent_events = [
                {
                    "timestamp": datetime.fromtimestamp(ev["epoch"]).isoformat(timespec="seconds"),
                    "status": ev["status"],
                }
                for ev in history[-50:]
            ]

            output["machines"][name] = {
                "current_status": status,
                "last_checked": now_iso,
                "utilization_24h": metrics,
                "recent_events": recent_events,
                "last_motion_ratio_percent": info.get("last_motion_ratio", 0.0),
                "last_motion_strength": info.get("last_motion_strength", 0.0),
            }

            if status == "active_machine":
                output["summary"]["active_machines"] += 1
            else:
                output["summary"]["inactive_machines"] += 1

        safe_json_save(UTILIZATION_LOG_FILE, output)

        # Keep the project's batch API integration. This payload is intentionally
        # status-focused; motion ratio is reported in notes, not as fake meters.
        batch_payloads = [
            {
                "machine_name": name,
                "camera_name": self.window_name,
                "status": "RUNNING" if info["current_status"] == "active_machine" else "STOPPED",
                "displacement_meters": 0.0,
                "direction": info.get("last_direction", "STATIONARY"),
                "notes": (
                    f"Cam3 motion ratio={info.get('last_motion_ratio', 0.0):.4f}% | "
                    f"strength={info.get('last_motion_strength', 0.0):.2f}"
                ),
            }
            for name, info in self.machines.items()
        ]
        if batch_payloads:
            backend_client.send_batch_status_update(batch_payloads)

        print(
            f"[{now_iso}] Cam3 status evaluation | "
            f"Running={output['summary']['active_machines']} | "
            f"Stopped={output['summary']['inactive_machines']}"
        )
        return output

    def _calculate_24h_utilization(self, machine_name: str, now_epoch: float) -> dict:
        events = self.machines[machine_name].get("history_24h", [])
        cutoff = now_epoch - WINDOW_24H_SECONDS

        if not events:
            return {
                "active_seconds": 0.0,
                "inactive_seconds": 0.0,
                "active_formatted": "00h 00m 00s",
                "inactive_formatted": "00h 00m 00s",
                "utilization_percentage": 0.0,
                "active_event_count": 0,
                "inactive_event_count": 0,
            }

        events = sorted(events, key=lambda item: item["epoch"])
        current_status = events[0]["status"]
        last_t = max(cutoff, events[0]["epoch"])
        active_seconds = 0.0
        active_count = 0
        inactive_count = 0

        for event in events:
            event_t = min(now_epoch, max(cutoff, event["epoch"]))
            duration = max(0.0, event_t - last_t)
            if current_status == "active_machine":
                active_seconds += duration

            if event["status"] == "active_machine":
                active_count += 1
            elif event["status"] == "inactive_machine":
                inactive_count += 1

            current_status = event["status"]
            last_t = event_t

        if current_status == "active_machine":
            active_seconds += max(0.0, now_epoch - last_t)

        active_seconds = min(
            float(WINDOW_24H_SECONDS),
            max(0.0, active_seconds),
        )
        inactive_seconds = max(
            0.0,
            float(WINDOW_24H_SECONDS) - active_seconds,
        )
        utilization = (
            active_seconds / float(WINDOW_24H_SECONDS)
        ) * 100.0

        return {
            "active_seconds": round(active_seconds, 1),
            "inactive_seconds": round(inactive_seconds, 1),
            "active_formatted": format_seconds(active_seconds),
            "inactive_formatted": format_seconds(inactive_seconds),
            "utilization_percentage": round(utilization, 2),
            "active_event_count": active_count,
            "inactive_event_count": inactive_count,
        }

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def draw_overlays(self, frame: np.ndarray, per_machine_results: Optional[dict] = None) -> np.ndarray:
        output = frame.copy()
        h, w = output.shape[:2]
        per_machine_results = per_machine_results or {}

        now = time.time()
        active_count = 0

        for name, info in self.machines.items():
            points = self._scaled_points_for_frame(
                info["points"],
                w,
                h,
            )
            if len(points) < 3:
                continue

            status = info.get("current_status", "inactive_machine")
            if status == "active_machine":
                color = (0, 255, 0)
                label = "RUNNING"
                active_count += 1
            else:
                color = (0, 0, 255)
                label = "IDLE"

            # Fill ROI lightly.
            pts = np.asarray(points, dtype=np.int32)
            overlay = output.copy()
            cv2.fillPoly(overlay, [pts], color)
            output = cv2.addWeighted(overlay, 0.10, output, 0.90, 0)

            result = per_machine_results.get(name, {})
            motion_mask = result.get("motion_mask")
            if motion_mask is None:
                motion_mask = info.get("motion_mask")

            if self.show_motion_mask and motion_mask is not None:
                rect = result.get("rect") or info.get("last_rect")
                if rect is not None:
                    rx, ry, rw, rh = rect
                    mh, mw = motion_mask.shape[:2]
                    if mh == rh and mw == rw:
                        region = output[ry:ry + rh, rx:rx + rw]
                        region[motion_mask > 0] = (255, 255, 0)
                        output[ry:ry + rh, rx:rx + rw] = region

            cv2.polylines(
                output,
                [pts],
                True,
                color,
                3,
                cv2.LINE_AA,
            )

            # Center label.
            moments = cv2.moments(pts)
            if moments["m00"]:
                cx = int(moments["m10"] / moments["m00"])
                cy = int(moments["m01"] / moments["m00"])
            else:
                cx, cy = points[0]

            ratio = float(info.get("last_motion_ratio", 0.0))
            strength = float(info.get("last_motion_strength", 0.0))
            direction = info.get("last_direction", "STATIONARY")
            metrics_text = ""
            if getattr(self, "_draw_utilization", True):
                metrics = self._calculate_24h_utilization(name, now)
                metrics_text = f" | Util {metrics['utilization_percentage']:.1f}%"

            text = (
                f"{name}: {label} | "
                f"{ratio:.2f}% | "
                f"{direction}{metrics_text}"
            )

            (tw, th), _ = cv2.getTextSize(
                text,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                1,
            )
            bx1 = max(0, min(w - tw - 14, cx - tw // 2 - 7))
            by1 = max(5, cy - th // 2 - 8)
            bx2 = min(w - 1, bx1 + tw + 14)
            by2 = min(h - 1, by1 + th + 12)

            cv2.rectangle(
                output,
                (bx1, by1),
                (bx2, by2),
                (0, 0, 0),
                -1,
            )
            cv2.rectangle(
                output,
                (bx1, by1),
                (bx2, by2),
                color,
                2,
            )
            cv2.putText(
                output,
                text,
                (bx1 + 7, by2 - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # Current manual drawing.
        if self.drawing_points:
            pts = np.asarray(self.drawing_points, dtype=np.int32)
            if len(pts) >= 2:
                cv2.polylines(output, [pts], False, (0, 255, 255), 2)
            for idx, point in enumerate(self.drawing_points):
                cv2.circle(output, point, 5, (0, 255, 255), -1)
                cv2.putText(
                    output,
                    f"P{idx + 1}",
                    (point[0] + 7, point[1] - 7),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 255),
                    1,
                )

        # HUD.
        hud_h = 70 + max(1, len(self.machines)) * 26
        cv2.rectangle(
            output,
            (12, 12),
            (470, min(h - 12, 12 + hud_h)),
            (0, 0, 0),
            -1,
        )
        cv2.rectangle(
            output,
            (12, 12),
            (470, min(h - 12, 12 + hud_h)),
            (255, 255, 255),
            1,
        )

        cv2.putText(
            output,
            "CAMERA 3 - HARD PIXEL MOTION",
            (22, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
        )
        cv2.putText(
            output,
            f"Running: {active_count}/{len(self.machines)}",
            (22, 57),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (220, 220, 220),
            1,
        )

        y_offset = 82
        for name, info in self.machines.items():
            status = info.get("current_status", "inactive_machine")
            color = (0, 255, 0) if status == "active_machine" else (0, 0, 255)
            ratio = info.get("last_motion_ratio", 0.0)
            strength = info.get("last_motion_strength", 0.0)
            short_ratio = info.get("last_short_ratio", ratio / 100.0)
            long_ratio = info.get("last_long_ratio", 0.0)
            text = (
                f"{name}: {'RUNNING' if status == 'active_machine' else 'IDLE'} "
                f"S:{short_ratio:.3f} L:{long_ratio:.3f} "
                f"C:{strength:.1f}"
            )
            cv2.putText(
                output,
                text,
                (22, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                color,
                1,
            )
            y_offset += 25

        footer = (
            "[ROI] Left-click | Drag point | Right-click/Enter/F finish | "
            "U/Backspace undo | N new ROI | T mask | E evaluate | Q quit"
        )
        cv2.putText(
            output,
            footer,
            (12, h - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (200, 200, 200),
            1,
        )

        return output

    # ------------------------------------------------------------------
    # Live Camera 3
    # ------------------------------------------------------------------

    def start(self, setup_roi: bool = False, reference_frame: Optional[str] = None):
        """Start Camera 3 RTSP motion detection."""
        if setup_roi:
            reference_frame = reference_frame or find_first_reference_frame()
            if reference_frame is None:
                print(
                    "[Cam3Motion] --setup-roi was requested, but no captured "
                    "frame was found. Put frames in captured_frames/ or pass "
                    "--reference-frame PATH."
                )
                return
            if not self.configure_roi_from_reference_frame(reference_frame):
                return

        # Start backend worker.
        backend_client.start()

        cfg = camera_health_logger.get_camera_config(CAMERA_ID)
        if cfg and cfg.get("rtsp_url"):
            self.rtsp_url = cfg["rtsp_url"]

        # Fall back to centralized config if the health logger has no entry.
        if not self.rtsp_url:
            self.rtsp_url = get_camera_url(CAMERA_ID, DEFAULT_RTSP_URL)

        print(f"[{self.window_name}] Starting Camera 3 RTSP: {self.rtsp_url}")

        self.reader = RtspStreamReader(
            self.rtsp_url,
            camera_id=CAMERA_ID,
            frame_timeout=4.0,
        )
        self.reader.start()

        cv2.namedWindow(
            self.window_name,
            cv2.WINDOW_NORMAL,
        )
        cv2.resizeWindow(
            self.window_name,
            1100,
            700,
        )
        cv2.setMouseCallback(
            self.window_name,
            self._mouse_callback,
        )

        placeholder = np.zeros((600, 900, 3), dtype=np.uint8)
        cv2.putText(
            placeholder,
            "CAMERA 3 CONNECTING...",
            (245, 290),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 255),
            2,
        )

        try:
            while True:
                frame = self.reader.read()

                if frame is not None:
                    self.last_frame_time = time.time()
                    result = self.process_frame(frame)
                    if result is not None:
                        cv2.imshow(self.window_name, result)
                else:
                    self.process_frame(None)
                    no_signal = placeholder.copy()
                    attempt = getattr(self.reader, "reconnect_attempt", 0)
                    cv2.putText(
                        no_signal,
                        f"Retrying... ({attempt})",
                        (20, 550),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (150, 150, 150),
                        1,
                    )
                    cv2.imshow(self.window_name, no_signal)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                if key in (8, ord("u"), 127):
                    if self.drawing_points:
                        removed = self.drawing_points.pop()
                        print(f"[{self.window_name}] Undid point {removed}")

                elif key == ord("d"):
                    if self.drawing_points:
                        removed = self.drawing_points.pop()
                        print(f"[{self.window_name}] Deleted point {removed}")

                elif key in (13, ord("f")):
                    self.finish_current_machine()

                elif key == ord("e"):
                    self.evaluate_and_log_utilization()

                elif key == ord("t"):
                    self.show_motion_mask = not self.show_motion_mask
                    print(f"[{self.window_name}] Motion mask = {self.show_motion_mask}")

                elif key == ord("n"):
                    self.drawing_points = []
                    self.active_drawing_name = self._get_next_machine_name()
                    print(f"[{self.window_name}] Drawing {self.active_drawing_name}")

                elif key == ord("c"):
                    self.machines = {}
                    self.drawing_points = []
                    self.active_drawing_name = DEFAULT_MACHINE_NAME
                    self.save_polygon_config()
                    print(f"[{self.window_name}] Cleared all Cam3 ROIs")

                elif key == ord("s"):
                    self.save_polygon_config()

        except KeyboardInterrupt:
            print(f"\n[{self.window_name}] Stopping...")

        finally:
            if self.reader is not None:
                self.reader.stop()
                self.reader = None
            backend_client.stop()
            cv2.destroyAllWindows()
            print(f"[{self.window_name}] Exit complete.")

    # ------------------------------------------------------------------
    # Offline video test mode
    # ------------------------------------------------------------------

    def process_video_file(
        self,
        video_path: str,
        output_video: Optional[str] = None,
        csv_path: Optional[str] = None,
        display: bool = True,
        max_width: int = 960,
    ) -> dict:
        """Run exactly the Camera 3 motion algorithm against an MP4 for testing."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open test video: {video_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        # Scale saved ROI if config contains a reference resolution.
        if not self.machines:
            raise RuntimeError(
                "No Camera 3 ROI is configured. Run with --setup-roi first "
                "or provide polygon_config.json."
            )

        # Offline testing can use a smaller frame while preserving the same
        # ratios and ROI shape. Production RTSP remains full resolution.
        # The source video resolution becomes the temporary scaling reference
        # so a polygon selected on the original video remains valid after the
        # test frame is resized.
        old_reference_width = self.reference_width
        old_reference_height = self.reference_height
        self.reference_width = width
        self.reference_height = height
        self._roi_aspect_warning_shown = True

        scale = min(1.0, float(max_width) / float(width)) if max_width else 1.0
        test_width = max(2, int(round(width * scale)))
        test_height = max(2, int(round(height * scale)))

        if test_width != width or test_height != height:
            test_width -= test_width % 2
            test_height -= test_height % 2

        writer = None
        if output_video:
            os.makedirs(os.path.dirname(output_video) or ".", exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                output_video,
                fourcc,
                fps,
                (test_width, test_height),
                True,
            )
            if not writer.isOpened():
                raise RuntimeError(f"Could not create output video: {output_video}")

        csv_file = None
        csv_writer = None
        if csv_path:
            os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
            csv_file = open(csv_path, "w", newline="", encoding="utf-8")
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow([
                "frame",
                "time_sec",
                "machine",
                "status",
                "short_ratio",
                "long_ratio",
                "motion_strength",
                "motion_pixels",
                "direction",
            ])

        # Reset frame-local state for a clean offline run.
        old_direction_setting = self.enable_direction
        old_draw_utilization = getattr(self, "_draw_utilization", True)
        self.enable_direction = False
        self._draw_utilization = False
        for info in self.machines.values():
            info["frame_history"] = deque(maxlen=LONG_GAP + 1)
            info["moving_confirm_count"] = 0
            info["static_confirm_count"] = 0
            info["current_status"] = "inactive_machine"
            info["motion_mask"] = None
            info["last_motion_ratio"] = 0.0
            info["last_short_ratio"] = 0.0
            info["last_long_ratio"] = 0.0
            info["last_motion_strength"] = 0.0
            info["last_direction"] = "STATIONARY"

        status_counts = {name: {"RUNNING": 0, "STATIC": 0} for name in self.machines}
        transition_events = []
        rows = 0

        print("[Cam3Motion] Offline video test")
        print(f"  Input: {video_path}")
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps:.2f}")
        print(f"  Frames: {frame_count}")
        print()

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame.shape[1] != test_width or frame.shape[0] != test_height:
                frame = cv2.resize(frame, (test_width, test_height), interpolation=cv2.INTER_AREA)

            time_sec = rows / fps

            per_machine = {}
            previous_status = {
                name: info.get("current_status", "inactive_machine")
                for name, info in self.machines.items()
            }

            for name, info in self.machines.items():
                result = self._update_machine(name, info, frame)
                if result is None:
                    continue

                # Save latest ratios for HUD.
                info["last_short_ratio"] = result["short_ratio"]
                info["last_long_ratio"] = result["long_ratio"]

                per_machine[name] = result

                state_name = (
                    "RUNNING"
                    if info["current_status"] == "active_machine"
                    else "STATIC"
                )
                status_counts[name][state_name] += 1

                if previous_status[name] != info["current_status"]:
                    transition_events.append({
                        "frame": rows,
                        "time_sec": round(time_sec, 3),
                        "machine": name,
                        "status": state_name,
                        "short_ratio": round(result["short_ratio"], 6),
                        "long_ratio": round(result["long_ratio"], 6),
                    })

                if csv_writer:
                    csv_writer.writerow([
                        rows,
                        f"{time_sec:.3f}",
                        name,
                        state_name,
                        f"{result['short_ratio']:.6f}",
                        f"{result['long_ratio']:.6f}",
                        f"{result['strength']:.3f}",
                        info.get("last_motion_pixels", 0),
                        result["direction"],
                    ])

            # Rendering uses the results calculated above.
            rendered = self.draw_overlays(
                frame,
                per_machine_results=per_machine,
            )

            if writer:
                writer.write(rendered)

            if display:
                cv2.imshow("Cam3 - Offline Motion Test", rendered)
                key = cv2.waitKey(max(1, int(round(1000 / fps)))) & 0xFF
                if key == ord("q"):
                    break

            rows += 1

        cap.release()
        if writer:
            writer.release()
        if csv_file:
            csv_file.close()
        if display:
            cv2.destroyAllWindows()

        self.enable_direction = old_direction_setting
        self._draw_utilization = old_draw_utilization
        self.reference_width = old_reference_width
        self.reference_height = old_reference_height
        self._roi_aspect_warning_shown = False

        result = {
            "input_video": video_path,
            "frames_processed": rows,
            "fps": fps,
            "resolution": [width, height],
            "duration_sec": rows / fps if fps > 0 else 0.0,
            "status_counts": status_counts,
            "transition_events": transition_events,
            "output_video": output_video,
            "csv_path": csv_path,
        }

        print("\n[Cam3Motion] Test complete")
        print(json.dumps(result, indent=2))
        return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(
        description="Camera 3 machine motion detector"
    )
    parser.add_argument(
        "--setup-roi",
        action="store_true",
        help="Select Cam3 polygon ROI from a captured reference frame, save it, then start live RTSP.",
    )
    parser.add_argument(
        "--reference-frame",
        default=None,
        help="Reference image to use with --setup-roi.",
    )
    parser.add_argument(
        "--test-video",
        default=None,
        help="Run the same motion algorithm against an MP4 instead of starting RTSP.",
    )
    parser.add_argument(
        "--output-video",
        default=None,
        help="Annotated MP4 path for --test-video.",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="CSV path for per-frame motion values during --test-video.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable the OpenCV window in --test-video mode.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    detector = MultiMachineMotionDetector(
        DEFAULT_RTSP_URL,
        diff_threshold=DIFF_THRESHOLD,
    )

    if args.test_video:
        if args.setup_roi:
            reference = args.reference_frame or find_first_reference_frame()
            if reference is None:
                raise RuntimeError(
                    "No reference frame found. Put it in captured_frames/ or use --reference-frame."
                )
            if not detector.configure_roi_from_reference_frame(reference):
                return

        output_video = args.output_video
        csv_path = args.csv

        if not output_video:
            stem = os.path.splitext(os.path.basename(args.test_video))[0]
            output_video = os.path.join(
                PROJECT_DIR,
                "cam3_test_output",
                f"{stem}_motion_test.mp4",
            )

        if not csv_path:
            stem = os.path.splitext(os.path.basename(args.test_video))[0]
            csv_path = os.path.join(
                PROJECT_DIR,
                "cam3_test_output",
                f"{stem}_motion_test.csv",
            )

        detector.process_video_file(
            args.test_video,
            output_video=output_video,
            csv_path=csv_path,
            display=not args.no_display,
        )
        return

    detector.start(
        setup_roi=args.setup_roi,
        reference_frame=args.reference_frame,
    )


if __name__ == "__main__":
    main()
