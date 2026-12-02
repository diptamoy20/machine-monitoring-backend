"""Direct HTTP sync helpers for machine status, snapshots, and detection clips."""

from datetime import datetime
import logging
import requests

from ml_core.api_client.config import API_BASE_URL

logger = logging.getLogger(__name__)

_STATUS_MAP = {
    "running": "running",
    "active": "running",
    "active_machine": "running",
    "stopped": "stop",
    "stop": "stop",
    "inactive_machine": "stop",
    "idle": "standby",
}


def normalize_api_status(status: str) -> str:
    return _STATUS_MAP.get((status or "").lower(), (status or "stop").lower())


def patch_machine_running_status(
    machine_id: str,
    status: str,
    api_base_url: str = API_BASE_URL,
    detected_at: str | None = None,
) -> bool:
    """PATCH /api/machines/{machine_id} with normalized running/stop status on log change."""
    if not api_base_url:
        return False

    api_status = normalize_api_status(status)
    payload = {
        "status": api_status,
        "detected_at": detected_at or datetime.now().astimezone().isoformat(),
    }
    try:
        resp = requests.patch(
            f"{api_base_url}/api/machines/{machine_id}",
            json=payload,
            timeout=5,
        )
        if resp.status_code == 200:
            print(f"[STATUS SYNCED] {machine_id} -> {api_status}")
            return True
        print(f"[STATUS SYNC FAILED] {machine_id} HTTP {resp.status_code}: {resp.text[:200]}")
    except requests.exceptions.RequestException as e:
        print(f"[STATUS SYNC ERROR] {machine_id}: {e}")
    return False


def patch_machine_camera_status(
    machine_id: str,
    is_online: bool,
    api_base_url: str = API_BASE_URL,
    detected_at: str | None = None,
) -> bool:
    """PATCH /api/machines/{machine_id} with camera_status (and detected_at if online)."""
    if not api_base_url:
        return False

    new_status = "online" if is_online else "offline"
    patch_payload = {"camera_status": new_status}
    if is_online:
        patch_payload["detected_at"] = detected_at or datetime.now().astimezone().isoformat()

    try:
        requests.patch(
            f"{api_base_url}/api/machines/{machine_id}",
            json=patch_payload,
            timeout=10,
        )
        return True
    except requests.exceptions.RequestException as e:
        print(f"[CAMERA STATUS UPDATE ERROR] {machine_id}: {e}")
        return False


def notify_machine_snapshot(
    machine_id: str,
    status: str,
    image_url: str,
    api_base_url: str = API_BASE_URL,
    detected_at: str | None = None,
) -> bool:
    """PATCH /api/machines/{machine_id} immediately when a snapshot thumbnail is saved."""
    if not api_base_url:
        return False

    api_status = normalize_api_status(status)
    payload = {
        "status": api_status,
        "image_url": image_url,
        "detected_at": detected_at or datetime.now().astimezone().isoformat(),
    }
    try:
        requests.patch(
            f"{api_base_url}/api/machines/{machine_id}",
            json=payload,
            timeout=5,
        )
        return True
    except Exception as e:
        print(f"[THUMBNAIL SYNC FAILED] {machine_id}: {e}")
        return False


def dispatch_detection_clip(
    machine_id: str,
    status: str,
    video_url: str,
    image_url: str | None = None,
    api_base_url: str = API_BASE_URL,
    detected_at: str | None = None,
) -> None:
    """PATCH /api/machines/{machine_id} and POST /api/detections after saving a video clip."""
    if not api_base_url:
        return

    api_status = normalize_api_status(status)
    ts = detected_at or datetime.now().astimezone().isoformat()

    patch_payload = {
        "status": api_status,
        "video_url": video_url,
        "detected_at": ts,
    }
    if image_url:
        patch_payload["image_url"] = image_url

    try:
        res = requests.patch(
            f"{api_base_url}/api/machines/{machine_id}",
            json=patch_payload,
            timeout=5,
        )
        if res.status_code == 200:
            logger.info(f"[API UPDATE OK] {machine_id} -> {patch_payload}")
        else:
            logger.warning(f"[API UPDATE HTTP {res.status_code}] {machine_id}: {res.text}")
    except Exception as e:
        print(f"[API VIDEO PATCH ERROR] {machine_id}: {e}")
        logger.warning(f"[API UPDATE FAILED] {machine_id}: {e}")

    try:
        history_payload = {
            "mc_id": machine_id,
            "status": api_status,
            "video_url": video_url,
            "detected_at": ts,
        }
        requests.post(
            f"{api_base_url}/api/detections",
            json=history_payload,
            timeout=5,
        )
    except Exception:
        pass


def patch_machine_video_url(
    machine_id: str,
    video_url: str,
    api_base_url: str = API_BASE_URL,
    detected_at: str | None = None,
) -> None:
    """PATCH /api/machines/{machine_id} with a rolling continuous video_url."""
    if not api_base_url:
        return
    try:
        payload = {
            "video_url": video_url,
            "detected_at": detected_at or datetime.now().astimezone().isoformat(),
        }
        requests.patch(
            f"{api_base_url}/api/machines/{machine_id}",
            json=payload,
            timeout=5,
        )
    except Exception:
        pass

