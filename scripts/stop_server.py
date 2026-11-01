"""Stop a CivicLens server that was started outside the terminal.

The app records its process in ``.civiclens.pid`` at startup. If the browser
was closed without using the in-app Exit control, this helper can terminate
that server directly by reading the file.

Usage:
    python scripts/stop_server.py
    python scripts/stop_server.py --pid 12345
    python scripts/stop_server.py --force
"""

from __future__ import annotations

import argparse
import ctypes
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PID_FILE = PROJECT_ROOT / ".civiclens.pid"


def _read_pid(pid_file: Path) -> int | None:
    if not pid_file.exists():
        return None
    try:
        # utf-8-sig tolerates a BOM left behind by editors or shells that
        # rewrite the file; the app itself writes plain UTF-8.
        text = pid_file.read_text(encoding="utf-8-sig").strip()
        return int(text) if text else None
    except (OSError, ValueError):
        return None


def _process_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        # os.kill(pid, 0) is destructive on Windows (it calls
        # TerminateProcess), so query the exit code through the Win32 API.
        process_query_limited_information = 0x1000
        still_active = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == still_active
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _looks_like_python(pid: int) -> bool:
    """Best-effort guard against terminating an unrelated reused PID."""
    try:
        if os.name == "nt":
            result = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            lowered = (result.stdout or "").lower()
            return "python" in lowered or "streamlit" in lowered
        cmdline = Path(f"/proc/{pid}/cmdline")
        if cmdline.exists():
            return b"streamlit" in cmdline.read_bytes() or b"python" in cmdline.read_bytes()
    except Exception:
        pass
    return True


def _stop(pid: int) -> bool:
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
        else:
            os.kill(pid, signal.SIGTERM)
        for _ in range(20):
            if not _process_alive(pid):
                return True
            time.sleep(0.25)
        if os.name != "nt":
            os.kill(pid, signal.SIGKILL)
        return not _process_alive(pid)
    except OSError as exc:
        print(f"Could not stop PID {pid}: {exc}")
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Stop a running CivicLens Streamlit server.")
    parser.add_argument("--pid", type=int, default=None, help="Process ID to stop instead of reading the pid file.")
    parser.add_argument(
        "--pid-file",
        type=Path,
        default=DEFAULT_PID_FILE,
        help=f"Path to the pid file (default: {DEFAULT_PID_FILE}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Skip the best-effort Python/Streamlit process check.",
    )
    args = parser.parse_args()

    pid = args.pid or _read_pid(args.pid_file)
    if not pid:
        if args.pid_file.exists():
            print(f"Could not read a process ID from {args.pid_file}.")
        else:
            print("No pid file found and no --pid given.")
        print("If the server is still running, press Ctrl+C in its terminal window.")
        return 1
    if pid == os.getpid():
        print("Refusing to stop the helper process itself.")
        return 1
    if not _process_alive(pid):
        print(f"PID {pid} is not running. Removing the stale pid file.")
        try:
            args.pid_file.unlink(missing_ok=True)
        except OSError:
            pass
        return 1
    if not args.force and not _looks_like_python(pid):
        print(f"PID {pid} does not look like a Python/Streamlit process. Use --force only if you are certain.")
        return 1

    print(f"Stopping CivicLens server (PID {pid})…")
    if _stop(pid):
        print("Stopped.")
        try:
            args.pid_file.unlink(missing_ok=True)
        except OSError:
            pass
        return 0
    print("The process did not exit. Stop it from Task Manager or with Ctrl+C in its terminal.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
