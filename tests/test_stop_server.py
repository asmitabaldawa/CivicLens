"""Tests for the standalone server stop helper."""

from __future__ import annotations

import os
import subprocess
import sys

from scripts import stop_server


def _dead_pid() -> int:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait(timeout=30)
    return child.pid


def test_read_pid_tolerates_bom_and_whitespace(tmp_path):
    pid_file = tmp_path / ".civiclens.pid"
    pid_file.write_bytes(b"\xef\xbb\xbf12345\r\n")
    assert stop_server._read_pid(pid_file) == 12345


def test_read_pid_missing_or_invalid(tmp_path):
    assert stop_server._read_pid(tmp_path / "missing.pid") is None

    invalid = tmp_path / "invalid.pid"
    invalid.write_text("not-a-pid", encoding="utf-8")
    assert stop_server._read_pid(invalid) is None


def test_process_alive_current_and_dead():
    assert stop_server._process_alive(os.getpid())
    assert not stop_server._process_alive(_dead_pid())
    assert not stop_server._process_alive(-1)


def test_main_removes_stale_pid_file(tmp_path, monkeypatch, capsys):
    pid_file = tmp_path / ".civiclens.pid"
    pid_file.write_text(str(_dead_pid()), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["stop_server.py", "--pid-file", str(pid_file)])

    assert stop_server.main() == 1
    assert not pid_file.exists()
    assert "not running" in capsys.readouterr().out.lower()


def test_main_reports_unreadable_pid_file(tmp_path, monkeypatch, capsys):
    pid_file = tmp_path / ".civiclens.pid"
    pid_file.write_text("", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["stop_server.py", "--pid-file", str(pid_file)])

    assert stop_server.main() == 1
    assert "could not read" in capsys.readouterr().out.lower()


def test_main_refuses_to_stop_itself(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["stop_server.py", "--pid", str(os.getpid())])

    assert stop_server.main() == 1
    assert "refusing" in capsys.readouterr().out.lower()
