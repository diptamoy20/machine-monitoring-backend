"""
Entry point. Runs machine status verification across all configured videos:
- Loads/generates ROIs per video, each with a persistent unique machine_id
- Runs the classifier on each ROI per frame (letterbox + smoothing + confidence floor)
- Tracks cumulative runtime/downtime/idle time per machine and writes a
  real-time utilization log (overwritten each time a video finishes)
- Triggers a one-time 30s clip recording + snapshot image per machine on a
  confident running/stopped detection, auto-moves both to the static folder,
  and notifies the API so the machine's live status stays in sync
- Displays a live overlay window per video
"""

import os
import sys
import cv2
import numpy as np
from ultralytics import YOLO

_ML_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_ML_CORE_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
if _ML_CORE_DIR not in sys.path:
    sys.path.insert(0, _ML_CORE_DIR)

from ml_core.rtsp_reader import RtspStreamReader
from ml_core import config

CAMERA_INDEX = 1


def on_connect():
    print(">>> STREAM RESTORED <<<")


def on_disconnect():
    print(">>> STREAM LOST - RECOVERING... <<<")


def main():
    rtsp_url = config.RTSP_URLS[CAMERA_INDEX]

    print(f"Testing camera index {CAMERA_INDEX}: {rtsp_url}")
    print("Initializing ULTIMATE RTSP Reader...")

    reader = RtspStreamReader(
        rtsp_url,
        frame_timeout=4.0,
        on_connect=on_connect,
        on_disconnect=on_disconnect
    )
    reader.start()

    window_name = "Ultimate RTSP"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    placeholder_frame = np.zeros((600, 800, 3), dtype=np.uint8)
    cv2.putText(placeholder_frame, "NO SIGNAL", (250, 300),
               cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
    cv2.putText(placeholder_frame, "Connecting...", (320, 360),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 1)

    try:
        while True:
            frame = reader.read()

            if frame is not None:
                metrics = reader.get_metrics()
                h, w = frame.shape[:2]

                cv2.putText(frame, f"FPS: {metrics['fps']:.1f}", (20, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                tech_text = f"Proto: {metrics['strategy']} | Drops: {metrics['dropped']} | Retries: {metrics['reconnects']}"
                cv2.putText(frame, tech_text, (20, h - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

                cv2.imshow(window_name, frame)
            else:
                current_placeholder = placeholder_frame.copy()
                cv2.putText(current_placeholder, f"Retrying... ({reader.reconnect_attempt})", (10, 580),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)

                cv2.imshow(window_name, current_placeholder)

                if cv2.waitKey(100) & 0xFF == ord('q'):
                    break
                continue

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        reader.stop()
        cv2.destroyAllWindows()
        print("Clean exit.")


if __name__ == "__main__":
    main()
