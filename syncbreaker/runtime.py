"""Runtime time-budget helper for standalone and batch execution."""
import json
import time
from pathlib import Path


def deadline_epoch() -> int:
    path = Path(__file__).resolve().parents[1] / "GOAL.json"
    if not path.exists():
        return int(time.time()) + 86400 * 365
    goal = json.loads(path.read_text())
    deadline = goal.get("deadline_epoch")
    if isinstance(deadline, int) and deadline > 0:
        return deadline
    return int(time.time()) + 86400 * 365
