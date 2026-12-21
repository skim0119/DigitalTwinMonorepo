import threading
import unittest
from unittest.mock import MagicMock, patch

from twin.monitor import monitor_handler


class MonitorTest(unittest.TestCase):
    def test_stream_exits_on_shutdown(self):
        stopping = threading.Event()
        handler = monitor_handler(None, MagicMock(), {}, stopping)
        request = MagicMock(path="/api/stream")
        request.wfile.flush.side_effect = stopping.set
        with patch("twin.monitor.snapshot", side_effect=[{"owner": None}]):
            handler.do_GET(request)
        request.wfile.write.assert_called_once_with(b'data: {"owner": null}\n\n')
