"""
Interactive Boundary Setup & Live Cut Counter for Factory Machines.

Workflow:
1. Opens cutting machines one by one (MC-002, MC-003, MC-004, MC-005, MC-006).
2. Displays camera frame with machine's polygon ROI highlighted so you know where it is.
3. You click Point 1 (start) and Point 2 (end) to draw a single cutting boundary line.
4. Press ENTER or 's' to Save & Next machine (or 'r' to reset).
5. Saves all coordinates to cut_boundaries.json.
6. Immediately launches live detection & cut counting with YOLO in OpenCV!
"""

import os
import sys
import json
import time
import math
import cv2
import numpy as np
from dotenv import load_dotenv

ML_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(ML_CORE_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if ML_CORE_DIR not in sys.path:
    sys.path.insert(0, ML_CORE_DIR)

load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

from ml_core.cut_counter import cut_tracker, box_touches_line

CUTTING_MACHINES = [
    {"mc_id": "MC-002", "channel": 24, "name": "Cutting Machine 2 (Bay B)"},
    {"mc_id": "MC-003", "channel": 24, "name": "Cutting Machine 3 (Bay B)"},
    {"mc_id": "MC-004", "channel": 23, "name": "Cutting Machine 4 (Bay A)"},
    {"mc_id": "MC-005", "channel": 23, "name": "Cutting Machine 5 (Bay A)"},
    {"mc_id": "MC-006", "channel": 23, "name": "Cutting Machine 6 (Bay A)"},
]

ROI_CONFIG_PATH = os.path.join(PROJECT_ROOT, "roi_config.json")
BOUNDARIES_CONFIG_PATH = os.path.join(PROJECT_ROOT, "cut_boundaries.json")
YOLO_MODEL_PATH = os.path.join(PROJECT_ROOT, "best (6).pt")


def load_machine_polygons():
    """Loads existing machine polygon ROIs from roi_config.json."""
    if not os.path.exists(ROI_CONFIG_PATH):
        return {}
    try:
        with open(ROI_CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        poly_map = {}
        for ch_key, rois in data.items():
            for r in rois:
                mid = r.get("machine_id")
                pts = r.get("points")
                if mid and pts:
                    poly_map[mid] = np.array(pts, dtype=np.int32)
        return poly_map
    except Exception:
        return {}


def get_camera_frame(channel: int):
    """Gets a clean frozen frame from RTSP stream or local image/video fallback."""
    # 1. Try local snapshot
    local_img = os.path.join(PROJECT_ROOT, f"live_raw_ch{channel}.jpg")
    if os.path.exists(local_img):
        img = cv2.imread(local_img)
        if img is not None:
            return img

    for static_img in (
        os.path.join(PROJECT_ROOT, "backend_server", "app", "static", "images", f"live_channel_{channel}.jpg"),
        os.path.join(PROJECT_ROOT, "app", "static", "images", f"live_channel_{channel}.jpg"),
    ):
        if os.path.exists(static_img):
            img = cv2.imread(static_img)
            if img is not None:
                return img

    # 2. Try RTSP
    rtsp_url = os.getenv(f"RTSP_URL_{channel}", "")
    if rtsp_url:
        cap = cv2.VideoCapture(rtsp_url)
        if cap.isOpened():
            for _ in range(5):
                ret, frame = cap.read()
                if ret and frame is not None:
                    cap.release()
                    return frame
            cap.release()

    # 3. Try video file
    video_path = os.path.join(PROJECT_ROOT, "app", "static", "videos", f"live_channel_{channel}.mp4")
    if os.path.exists(video_path):
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            ret, frame = cap.read()
            cap.release()
            if ret and frame is not None:
                return frame

    # Blank canvas fallback
    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
    cv2.putText(canvas, f"Camera Channel {channel} - No Frame", (100, 360),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    return canvas


class SingleLineSelector:
    """Handles mouse click input to draw a single 2-point line boundary."""
    def __init__(self, base_frame, machine_info, polygon_pts=None):
        self.base_frame = base_frame.copy()
        self.mc_id = machine_info["mc_id"]
        self.mc_name = machine_info["name"]
        self.channel = machine_info["channel"]
        self.polygon_pts = polygon_pts

        self.points = []
        self.cursor_pos = None

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(self.points) < 2:
                self.points.append([x, y])
            else:
                # If already 2 points, clicking resets and starts new line
                self.points = [[x, y]]
        elif event == cv2.EVENT_MOUSEMOVE:
            self.cursor_pos = (x, y)
        elif event == cv2.EVENT_RBUTTONDOWN:
            if self.points:
                self.points.pop()

    def render(self):
        display = self.base_frame.copy()

        # 1. Highlight machine's existing polygon region in dim cyan/green
        if self.polygon_pts is not None and len(self.polygon_pts) >= 3:
            overlay = display.copy()
            cv2.fillPoly(overlay, [self.polygon_pts], (0, 200, 100))
            cv2.addWeighted(overlay, 0.18, display, 0.82, 0, display)
            cv2.polylines(display, [self.polygon_pts], isClosed=True, color=(0, 255, 120), thickness=2)

            # Label polygon
            M = cv2.moments(self.polygon_pts)
            cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else self.polygon_pts[0][0]
            cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else self.polygon_pts[0][1]
            cv2.putText(display, f"[{self.mc_id} AREA]", (cx - 50, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 120), 2)

        # 2. Draw user's line boundary
        if len(self.points) == 1 and self.cursor_pos is not None:
            # Drawing in progress (dashed preview to cursor)
            p1 = tuple(self.points[0])
            p2 = self.cursor_pos
            cv2.line(display, p1, p2, (0, 180, 255), 2, cv2.LINE_AA)
            cv2.circle(display, p1, 5, (0, 240, 255), -1, cv2.LINE_AA)
            cv2.circle(display, p2, 4, (0, 180, 255), -1, cv2.LINE_AA)

        elif len(self.points) >= 2:
            # Completed 2-point line
            p1 = tuple(self.points[0])
            p2 = tuple(self.points[1])
            cv2.line(display, p1, p2, (0, 240, 255), 3, cv2.LINE_AA)
            cv2.circle(display, p1, 6, (0, 255, 120), -1, cv2.LINE_AA)
            cv2.circle(display, p2, 6, (0, 255, 120), -1, cv2.LINE_AA)

            mid_x = (p1[0] + p2[0]) // 2
            mid_y = (p1[1] + p2[1]) // 2
            badge = f"{self.mc_id} BOUNDARY: {p1} -> {p2}"
            (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(display, (mid_x - tw // 2 - 4, mid_y - th - 6),
                          (mid_x + tw // 2 + 4, mid_y), (0, 0, 0), -1)
            cv2.putText(display, badge, (mid_x - tw // 2, mid_y - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 240, 255), 1, cv2.LINE_AA)

        # 3. Top Banner Instructions
        h, w = display.shape[:2]
        cv2.rectangle(display, (0, 0), (w, 55), (10, 12, 18), -1)
        cv2.line(display, (0, 55), (w, 55), (0, 240, 255), 2)

        title = f"CONFIGURING: {self.mc_id} - {self.mc_name} (Channel {self.channel})"
        cv2.putText(display, title, (20, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 240, 255), 2)

        if len(self.points) == 0:
            instr = "STEP 1: Click mouse to place Line START point"
            color = (255, 255, 255)
        elif len(self.points) == 1:
            instr = "STEP 2: Click mouse to place Line END point"
            color = (0, 240, 255)
        else:
            instr = "LINE READY! Press [ENTER] or [S] to Save & Next | [R] to Redraw"
            color = (0, 255, 120)

        cv2.putText(display, instr, (20, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

        help_text = "[ENTER / S] Save  |  [R] Reset  |  [Q] Skip machine"
        (htw, _), _ = cv2.getTextSize(help_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(display, help_text, (w - htw - 20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        return display


def configure_all_machines(target_mc: str = None):
    """Opens cutting machines for line boundary placement. If target_mc is provided, configures only that machine."""
    machines = CUTTING_MACHINES
    if target_mc:
        machines = [m for m in CUTTING_MACHINES if m["mc_id"] == target_mc]
        if not machines:
            print(f"Machine {target_mc} not found in cutting machines {list(m['mc_id'] for m in CUTTING_MACHINES)}")
            return

    print("=" * 70)
    print(f" FACTORY CUT BOUNDARY SETUP: Configuring {len(machines)} machine(s)")
    print("=" * 70)
    print("Instructions:")
    print("  1. Left-Click once for Line Start.")
    print("  2. Left-Click again for Line End.")
    print("  3. Press ENTER or 's' to Save & Advance.")
    print("  4. Press 'r' to Redraw current line.")
    print("=" * 70)

    polygons = load_machine_polygons()
    boundaries = {}
    if os.path.exists(BOUNDARIES_CONFIG_PATH):
        try:
            with open(BOUNDARIES_CONFIG_PATH, "r", encoding="utf-8") as f:
                boundaries = json.load(f)
        except Exception:
            boundaries = {}

    window_name = "Set Machine Cut Boundary"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    for idx, mc_info in enumerate(machines, 1):
        mid = mc_info["mc_id"]
        ch = mc_info["channel"]
        print(f"\n[{idx}/{len(machines)}] Opening {mid} ({mc_info['name']})...")

        frame = get_camera_frame(ch)
        selector = SingleLineSelector(frame, mc_info, polygon_pts=polygons.get(mid))
        cv2.setMouseCallback(window_name, selector.mouse_callback)

        saved = False
        while not saved:
            rendered = selector.render()
            cv2.imshow(window_name, rendered)
            key = cv2.waitKey(20) & 0xFF

            if key in (13, 32, ord("s"), ord("S")):  # Enter, Space, or 's'
                if len(selector.points) >= 2:
                    boundaries[mid] = {
                        "channel": ch,
                        "line": [selector.points[0], selector.points[1]]
                    }
                    print(f" -> Saved line for {mid}: {boundaries[mid]['line']}")
                    saved = True
                else:
                    print("Please click 2 points to define the line before saving!")

            elif key in (ord("r"), ord("R")):
                selector.points = []
                print(f"Reset line for {mid}.")

            elif key in (ord("q"), ord("Q"), 27):  # 'q' or ESC
                print(f"Skipped {mid}.")
                saved = True

    cv2.destroyWindow(window_name)

    # Save to cut_boundaries.json
    with open(BOUNDARIES_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(boundaries, f, indent=2)

    print("\n" + "=" * 70)
    print(f" SUCCESS! All boundaries saved to {BOUNDARIES_CONFIG_PATH}")
    print(" Starting LIVE detection & cut counting window...")
    print("=" * 70)


def run_live():
    """Runs live multi-camera YOLO detection with user's boundary lines drawn and debounced cut counting."""
    from ultralytics import YOLO

    print("\nLoading YOLO model from:", YOLO_MODEL_PATH)
    model = YOLO(YOLO_MODEL_PATH)

    # Open video / stream captures
    caps = {}
    for ch in (23, 24):
        # Prefer RTSP stream if available, otherwise local stream video
        rtsp = os.getenv(f"RTSP_URL_{ch}", "")
        cap = None
        if rtsp:
            cap = cv2.VideoCapture(rtsp)
            if not cap.isOpened():
                cap = None

        if cap is None:
            vid = os.path.join(PROJECT_ROOT, "app", "static", "videos", f"live_channel_{ch}.mp4")
            if os.path.exists(vid):
                cap = cv2.VideoCapture(vid)

        if cap is not None and cap.isOpened():
            caps[ch] = cap
            print(f"Channel {ch} feed active.")

    if not caps:
        print("Error: No active camera streams or video files available.")
        return

    win_name = "Factory AI Vision - LIVE Cut Monitoring [Press Q to Quit]"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1280, 720)

    active_channel = 24  # Start on Bay B (MC-002, MC-003)
    last_infer_time = 0.0
    cached_boxes = []

    print("\n[LIVE MONITORING RUNNING]")
    print("Controls:")
    print("  [TAB / C] Toggle between Camera Channel 24 (Bay B) and 23 (Bay A)")
    print("  [Q / ESC] Quit")

    while True:
        cap = caps.get(active_channel)
        if cap is None:
            time.sleep(0.04)
            continue

        ret, frame = cap.read()
        if not ret or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.04)
                continue

        now = time.time()
        # Run YOLO inference periodically (every ~0.15s)
        if now - last_infer_time >= 0.15:
            last_infer_time = now
            results = model.predict(frame, conf=0.35, verbose=False)[0]
            if results.boxes is not None and len(results.boxes) > 0:
                cached_boxes = results.boxes.xyxy.cpu().numpy()
            else:
                cached_boxes = []

        annotated = frame.copy()

        # Draw detected YOLO boxes
        for box in cached_boxes:
            bx1, by1, bx2, by2 = map(int, box)
            cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (255, 240, 0), 2)

        # Update cut tracking for machines on active channel
        ch_machines = [m for m in CUTTING_MACHINES if m["channel"] == active_channel]
        for m in ch_machines:
            mid = m["mc_id"]
            cut_tracker.update(mid, cached_boxes)

        # Draw cut boundaries and real-time counter badges
        cut_tracker.draw_overlay(annotated, active_channel)

        # Industrial HUD overlay
        hud = f"LIVE MONITORING | CH {active_channel} | Switch Cam: [TAB] | Exit: [Q]"
        cv2.rectangle(annotated, (15, 12), (560, 42), (0, 0, 0), -1)
        cv2.rectangle(annotated, (15, 12), (560, 42), (0, 240, 255), 1)
        cv2.putText(annotated, hud, (25, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 240, 255), 1)

        cv2.imshow(win_name, annotated)
        key = cv2.waitKey(25) & 0xFF

        if key in (ord("q"), ord("Q"), 27):
            break
        elif key in (9, ord("c"), ord("C")):  # TAB or 'c'
            active_channel = 23 if active_channel == 24 else 24
            print(f"Switched view to Channel {active_channel}")

    for c in caps.values():
        c.release()
    cv2.destroyAllWindows()
    print("\nLive cut monitoring closed cleanly.")


if __name__ == "__main__":
    target = None
    if len(sys.argv) > 1:
        arg = sys.argv[1].strip()
        if arg.isdigit():
            target = f"MC-{int(arg):03d}"
        else:
            target = arg.upper()
    configure_all_machines(target_mc=target)
    run_live()

