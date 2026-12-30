"""Local progress shared by the validation, scoring and native test processes."""

from fcntl import LOCK_EX, flock
import json
from pathlib import Path

WORK = Path("artifacts/matchbox/naturalvoices")
DASHBOARD = WORK / "dashboard-results.json"


def write(file, obj):
    file.parent.mkdir(exist_ok=True, parents=True)
    temporary = file.with_suffix(".pending")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temporary.replace(file)


def live(**values):
    publish(values)


def verification(**counters):
    """Append aggregate counts from later checks without losing the replay count."""
    if not all(type(v) in (int, float) for v in counters.values()):
        raise ValueError("Only numeric counters belong in the dashboard")
    publish({"verification": counters}, merge="verification")


def publish(values, merge=None):
    # The Swift harness and the reference evaluator may report concurrently.
    # Lock the sidecar because publishing replaces the JSON inode.
    DASHBOARD.parent.mkdir(parents=True, exist_ok=True)
    with DASHBOARD.with_suffix(".lock").open("a") as lock:
        flock(lock, LOCK_EX)
        data = json.loads(DASHBOARD.read_text()) if DASHBOARD.exists() else {}
        if merge is not None:
            values[merge] = data.get(merge, {}) | values[merge]
        write(DASHBOARD, data | values)
