"""Tests for ``Download._get_manager`` recovery from a dead manager subprocess.

The bug being guarded against: ``multiprocessing.Manager`` spawns a subprocess
that owns the shared-state socket.  If that subprocess dies, every later
``.Queue()`` call on the manager raises ``FileNotFoundError``.  Before the
liveness check, the class-level singleton stayed non-None forever, so the app
refused all further downloads until restarted.
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock, patch

import pytest


# Install minimal fakes for yt_dlp before importing ytdl, mirroring the pattern
# used by test_ytdl_utils.py so these tests run without the real yt-dlp.
fake_yt_dlp = types.ModuleType("yt_dlp")
fake_networking = types.ModuleType("yt_dlp.networking")
fake_impersonate = types.ModuleType("yt_dlp.networking.impersonate")
fake_utils = types.ModuleType("yt_dlp.utils")


class _ImpersonateTarget:
    @staticmethod
    def from_str(value):
        return value


fake_impersonate.ImpersonateTarget = _ImpersonateTarget
fake_networking.impersonate = fake_impersonate
fake_utils.STR_FORMAT_RE_TMPL = r"(?P<prefix>)%\((?P<has_key>(?P<key>{}))\)(?P<format>[-0-9.]*{})"
fake_utils.STR_FORMAT_TYPES = "diouxXeEfFgGcrsa"
fake_yt_dlp.networking = fake_networking
fake_yt_dlp.utils = fake_utils
sys.modules.setdefault("yt_dlp", fake_yt_dlp)
sys.modules.setdefault("yt_dlp.networking", fake_networking)
sys.modules.setdefault("yt_dlp.networking.impersonate", fake_impersonate)
sys.modules.setdefault("yt_dlp.utils", fake_utils)

import ytdl
from ytdl import Download


@pytest.fixture(autouse=True)
def _reset_manager():
    """Ensure each test starts and ends with ``Download.manager`` cleared."""
    Download.manager = None
    yield
    Download.manager = None


def _fake_manager(alive: bool, pid: int = 1234):
    proc = MagicMock()
    proc.is_alive.return_value = alive
    proc.pid = pid
    manager = MagicMock()
    manager._process = proc
    return manager


def test_get_manager_creates_when_none():
    new_manager = MagicMock()
    with patch.object(ytdl.multiprocessing, "Manager", return_value=new_manager) as factory:
        result = Download._get_manager()
    assert result is new_manager
    assert Download.manager is new_manager
    factory.assert_called_once_with()


def test_get_manager_reuses_live_manager():
    live = _fake_manager(alive=True)
    Download.manager = live
    with patch.object(ytdl.multiprocessing, "Manager") as factory:
        result = Download._get_manager()
    assert result is live
    factory.assert_not_called()
    live.shutdown.assert_not_called()


def test_get_manager_recreates_when_subprocess_dead():
    dead = _fake_manager(alive=False, pid=9999)
    Download.manager = dead
    new_manager = MagicMock()
    with patch.object(ytdl.multiprocessing, "Manager", return_value=new_manager) as factory:
        result = Download._get_manager()
    assert result is new_manager
    assert Download.manager is new_manager
    dead.shutdown.assert_called_once()
    factory.assert_called_once_with()


def test_get_manager_recreates_when_process_attr_missing():
    # Defensive: if a future Python release removes ``_process``, we should
    # treat the manager as suspect rather than blindly reusing it.
    stale = MagicMock(spec=[])
    Download.manager = stale
    new_manager = MagicMock()
    with patch.object(ytdl.multiprocessing, "Manager", return_value=new_manager):
        result = Download._get_manager()
    assert result is new_manager


def test_get_manager_swallows_shutdown_failure():
    # If the manager's subprocess is already gone, ``shutdown()`` may itself
    # raise — we must still replace the dead manager.
    dead = _fake_manager(alive=False)
    dead.shutdown.side_effect = OSError("already gone")
    Download.manager = dead
    new_manager = MagicMock()
    with patch.object(ytdl.multiprocessing, "Manager", return_value=new_manager):
        result = Download._get_manager()
    assert result is new_manager
    assert Download.manager is new_manager
