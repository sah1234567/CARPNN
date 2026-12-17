"""Check cancellation against temporary Python processes, without external tools."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from carpnn.legacy.runtime import JobCancelledError, default_command_runner


class CommandCancellationTest(unittest.TestCase):
    def test_pre_cancel_prevents_launch(self):
        stop = threading.Event()
        stop.set()
        with patch("subprocess.Popen") as launch:
            with self.assertRaises(JobCancelledError):
                default_command_runner([sys.executable, "-V"], cancel_event=stop)
            launch.assert_not_called()

    def test_output_and_nonzero_exit_preserved(self):
        stop = threading.Event()
        result = default_command_runner(
            [sys.executable, "-c", "import os; print(os.environ['TEST_OUTPUT'])"],
            env={"TEST_OUTPUT": "ready"}, cancel_event=stop,
        )
        self.assertEqual(result.stdout, "ready\n")
        with self.assertRaises(subprocess.CalledProcessError) as failed:
            default_command_runner(
                [sys.executable, "-c", "import sys; print('error', file=sys.stderr); sys.exit(7)"],
                cancel_event=stop,
            )
        self.assertEqual((failed.exception.returncode, failed.exception.stderr), (7, "error\n"))

    def test_stop_releases_descendant_resources_even_if_leader_exits_first(self):
        # A private listener lets us check resource release without probing unrelated PIDs.
        child = """
import signal, socket, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
sock = socket.socket()
sock.bind(('127.0.0.1', 0))
sock.listen()
Path('port').write_text(str(sock.getsockname()[1]))
time.sleep(20)
"""
        parent = """
import subprocess, sys, time
subprocess.Popen([sys.executable, '-c', sys.argv[1]])
time.sleep(20)
"""
        stop = threading.Event()
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as pool:
            future = pool.submit(
                default_command_runner, [sys.executable, "-c", parent, child], Path(tmp), cancel_event=stop,
            )
            marker = Path(tmp) / "port"
            try:
                deadline = time.monotonic() + 5
                while not (marker.exists() and marker.stat().st_size) and time.monotonic() < deadline:
                    time.sleep(0.05)
                port = int(marker.read_text())
            finally:
                stop.set()
            with self.assertRaises(JobCancelledError):
                future.result(timeout=8)
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", port))

    def test_timeout_terminates_descendant_and_raises_timeout_expired(self):
        child = """
import signal, socket, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
sock = socket.socket()
sock.bind(('127.0.0.1', 0))
sock.listen()
Path('port').write_text(str(sock.getsockname()[1]))
time.sleep(20)
"""
        parent = """
import subprocess, sys, time
subprocess.Popen([sys.executable, '-c', sys.argv[1]])
time.sleep(20)
"""
        with tempfile.TemporaryDirectory() as tmp:
            started = time.monotonic()
            with self.assertRaises(subprocess.TimeoutExpired):
                default_command_runner(
                    [sys.executable, "-c", parent, child], Path(tmp), timeout_seconds=0.8
                )
            elapsed = time.monotonic() - started
            self.assertLess(elapsed, 6.0)
            marker = Path(tmp) / "port"
            if marker.exists() and marker.stat().st_size:
                port = int(marker.read_text())
                with socket.socket() as probe:
                    probe.bind(("127.0.0.1", port))
