"""Filesystem anchors, computed once here instead of by counting parent dirs everywhere.

The app is meant to run from a checkout (the Docker image copies the source
tree) or an editable install. For other installs, point the writable locations
elsewhere with CHAT_DB_PATH, BYOM_DB_FILE / BYOM_KEY_FILE and HERMES_LOGS_DIR.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]  # <repo>/src/core/paths.py -> <repo>
LOGS_DIR = Path(os.getenv("HERMES_LOGS_DIR") or REPO_ROOT / "logs")
