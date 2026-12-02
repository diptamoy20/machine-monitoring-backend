"""Backend API Client package: all outgoing HTTP & WebSocket data synchronization."""

from ml_core.api_client.config import API_BASE_URL, MACHINE_STATUS_URL
from ml_core.api_client.status_client import (
    BackendStatusClient,
    backend_client,
    crop_machine_snapshot,
)
from ml_core.api_client.ws_client import LiveWebSocketClient
from ml_core.api_client.offline_session_tracker import OfflineSessionTracker
from ml_core.api_client.machine_api import (
    normalize_api_status,
    patch_machine_camera_status,
    notify_machine_snapshot,
    dispatch_detection_clip,
    patch_machine_video_url,
)
from ml_core.api_client.utilization_api import (
    fetch_utilization_state,
    sync_utilization_state,
)

__all__ = [
    "API_BASE_URL",
    "MACHINE_STATUS_URL",
    "BackendStatusClient",
    "backend_client",
    "crop_machine_snapshot",
    "LiveWebSocketClient",
    "OfflineSessionTracker",
    "normalize_api_status",
    "patch_machine_camera_status",
    "notify_machine_snapshot",
    "dispatch_detection_clip",
    "patch_machine_video_url",
    "fetch_utilization_state",
    "sync_utilization_state",
]

