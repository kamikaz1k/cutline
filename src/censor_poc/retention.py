from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path


SESSION_PATTERN = re.compile(
    r"^live-(?P<session>\d{8}-\d{6}-\d{3})-(?:raw|censored|report)\.(?:wav|json)$"
)


@dataclass(frozen=True)
class CleanupResult:
    examined_sessions: int
    deleted_sessions: tuple[str, ...]
    deleted_files: int
    reclaimed_bytes: int
    dry_run: bool


def _session_files(artifact_dir: Path) -> dict[str, list[Path]]:
    sessions: dict[str, list[Path]] = {}
    if not artifact_dir.exists():
        return sessions
    for path in artifact_dir.iterdir():
        match = SESSION_PATTERN.fullmatch(path.name)
        if match and path.is_file():
            sessions.setdefault(match.group("session"), []).append(path)
    return sessions


def _is_pinned(paths: list[Path]) -> bool:
    report = next((path for path in paths if path.name.endswith("-report.json")), None)
    if report is None:
        return False
    try:
        return bool(json.loads(report.read_text()).get("keep_for_eval", False))
    except (OSError, ValueError, TypeError):
        return False


def cleanup_sessions(
    artifact_dir: Path,
    *,
    retention_days: float = 7.0,
    keep_recent: int = 8,
    apply: bool = False,
    now: float | None = None,
) -> CleanupResult:
    """Delete only recognized, unpinned live-session bundles."""
    if retention_days < 0 or keep_recent < 0:
        raise ValueError("retention_days and keep_recent must be non-negative")
    current_time = time.time() if now is None else now
    sessions = _session_files(artifact_dir)
    ordered = sorted(
        sessions.items(),
        key=lambda item: max(path.stat().st_mtime for path in item[1]),
        reverse=True,
    )
    deleted_sessions: list[str] = []
    deleted_files = 0
    reclaimed_bytes = 0
    max_age_seconds = retention_days * 86_400

    for index, (session_id, paths) in enumerate(ordered):
        newest_mtime = max(path.stat().st_mtime for path in paths)
        too_old = current_time - newest_mtime > max_age_seconds
        beyond_count = index >= keep_recent
        if _is_pinned(paths) or not (too_old or beyond_count):
            continue
        deleted_sessions.append(session_id)
        for path in paths:
            reclaimed_bytes += path.stat().st_size
            deleted_files += 1
            if apply:
                path.unlink()

    return CleanupResult(
        examined_sessions=len(ordered),
        deleted_sessions=tuple(deleted_sessions),
        deleted_files=deleted_files,
        reclaimed_bytes=reclaimed_bytes,
        dry_run=not apply,
    )


def pin_session(artifact_dir: Path, session_id: str) -> Path:
    if not re.fullmatch(r"\d{8}-\d{6}-\d{3}", session_id):
        raise ValueError("Invalid session id")
    report = artifact_dir / f"live-{session_id}-report.json"
    payload = json.loads(report.read_text())
    payload["keep_for_eval"] = True
    report.write_text(json.dumps(payload, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect or apply live-session retention.")
    parser.add_argument("--artifact-dir", type=Path, default=Path.cwd() / "artifacts")
    parser.add_argument("--retention-days", type=float, default=7.0)
    parser.add_argument("--keep-recent", type=int, default=8)
    parser.add_argument("--apply", action="store_true", help="Delete eligible bundles")
    parser.add_argument("--pin", metavar="SESSION_ID", help="Permanently retain a session")
    args = parser.parse_args()
    if args.pin:
        print(f"Pinned {pin_session(args.artifact_dir, args.pin)}")
    result = cleanup_sessions(
        args.artifact_dir,
        retention_days=args.retention_days,
        keep_recent=args.keep_recent,
        apply=args.apply,
    )
    mode = "deleted" if args.apply else "would delete"
    mib = result.reclaimed_bytes / (1024 * 1024)
    print(
        f"Examined {result.examined_sessions} session(s); {mode} "
        f"{len(result.deleted_sessions)} bundle(s), {result.deleted_files} file(s), {mib:.2f} MiB."
    )
    for session_id in result.deleted_sessions:
        print(session_id)


if __name__ == "__main__":
    main()

