"""Direct HTTP sync helpers for machine utilization state and date-wise cut counts."""

from datetime import datetime
import json
import os
import requests

from ml_core.api_client.config import API_BASE_URL, PROJECT_ROOT

DEFAULT_CUT_COUNTS_PATH = os.path.join(PROJECT_ROOT, "cut_counts.json")
DEFAULT_UTILIZATION_STATE_PATH = os.path.join(PROJECT_ROOT, "utilization_state.json")


def fetch_utilization_state(api_base_url: str = API_BASE_URL) -> list | None:
    """GET /api/utilization to pre-sync today's DB utilization totals."""
    if not api_base_url:
        return None
    try:
        resp = requests.get(f"{api_base_url}/api/utilization", timeout=5)
        if resp.status_code == 200:
            return resp.json()
    except Exception as e:
        print(f"[UTILIZATION] DB pre-sync skipped (API unreachable): {e}")
    return None


def sync_utilization_state(
    date_str: str,
    today_data: dict,
    api_base_url: str = API_BASE_URL,
) -> bool:
    """POST /api/utilization/sync with today's runtime/downtime/offline totals."""
    if not api_base_url or not today_data:
        return False

    url = f"{api_base_url}/api/utilization/sync"
    try:
        response = requests.post(url, json={"data": today_data}, timeout=20)
        if response.status_code == 200:
            print(f"[UTILIZATION SYNCED] {len(today_data)} machine(s) for {date_str} -> {url}")
            return True
        print(f"[UTILIZATION SYNC FAILED] HTTP {response.status_code}: {response.text[:500]}")
    except requests.exceptions.RequestException as e:
        print(f"[UTILIZATION SYNC ERROR] Could not reach API: {e}")
    return False


def get_today_cut_counts(counts_path: str = DEFAULT_CUT_COUNTS_PATH) -> dict[str, int]:
    """Read today's (DD-MM-YY) date-wise cut counts per machine from cut_counts.json."""
    if not os.path.exists(counts_path):
        return {}
    today_key = datetime.now().strftime("%d-%m-%y")
    try:
        with open(counts_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        counts: dict[str, int] = {}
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


def sync_cut_counts_to_utilization(
    api_base_url: str = API_BASE_URL,
    counts_path: str = DEFAULT_CUT_COUNTS_PATH,
    state_path: str = DEFAULT_UTILIZATION_STATE_PATH,
) -> bool:
    """
    Build today's UtilizationSyncRequest payload with date-wise product_count
    from cut_counts.json and POST to /api/utilization/sync.
    """
    cut_counts = get_today_cut_counts(counts_path)
    if not cut_counts or not api_base_url:
        return False

    today_iso = datetime.now().strftime("%Y-%m-%d")
    today_state: dict = {}
    if os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                full_state = json.load(f)
            today_state = full_state.get(today_iso, {})
        except Exception:
            today_state = {}

    payload_data: dict = {}
    for mc_id, count_val in cut_counts.items():
        base = dict(today_state.get(mc_id, {}))
        payload_data[mc_id] = {
            "runtime": float(base.get("runtime", 0.0)),
            "downtime": float(base.get("downtime", 0.0)),
            "idle": float(base.get("idle", 0.0)),
            "total_available_time": float(base.get("total_available_time", 0.0)),
            "total_available_time_formatted": str(base.get("total_available_time_formatted", "0h 0m 0s")),
            "utilization_percent": float(base.get("utilization_percent", 0.0)),
            "undetected_time": float(base.get("undetected_time", 0.0)),
            "offline_time": float(base.get("offline_time", 0.0)),
            "total_time": float(base.get("total_time", 0.0)),
            "product_count": int(count_val),
        }

    return sync_utilization_state(today_iso, payload_data, api_base_url=api_base_url)

