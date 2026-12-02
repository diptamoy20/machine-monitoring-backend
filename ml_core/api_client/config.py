"""Central configuration for outgoing backend API & WebSocket synchronization."""

import os
from dotenv import load_dotenv

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
MACHINE_STATUS_URL = os.getenv(
    "MACHINE_STATUS_URL", f"{API_BASE_URL}/api/machines/status"
)

