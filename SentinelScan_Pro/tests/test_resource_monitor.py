import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import psutil

from resource_monitor import ResourceMonitor


class ResourceMonitorTests(unittest.TestCase):
    def test_nonblocking_cpu_and_memory_samples(self):
        process = MagicMock()
        process.cpu_percent.return_value = 24.5
        process.memory_info.return_value = SimpleNamespace(rss=128 * 1024 * 1024)
        with patch("resource_monitor.psutil.cpu_percent", return_value=17.0) as cpu:
            with patch("resource_monitor.psutil.virtual_memory",
                       return_value=SimpleNamespace(available=4 * 1024 ** 3)):
                monitor = ResourceMonitor(interval_seconds=10, process=process)
                first = monitor.sample()
                second = monitor.sample()
        self.assertEqual(first["cpu_process_one_core_percent"], 24.5)
        self.assertEqual(first["cpu_system_percent"], 17.0)
        self.assertEqual(first["process_rss_mb"], 128.0)
        self.assertEqual(first["available_memory_gib"], 4.0)
        self.assertEqual(first, second)
        process.cpu_percent.assert_called_once_with(interval=None)
        cpu.assert_called_once_with(interval=None)

    def test_access_denied_returns_last_known_values_without_crashing(self):
        process = MagicMock()
        process.cpu_percent.side_effect = psutil.AccessDenied()
        monitor = ResourceMonitor(interval_seconds=0.25, process=process)
        with self.assertLogs("resource_monitor", level="WARNING"):
            result = monitor.sample(force=True)
        self.assertTrue(all(value is None for value in result.values()))


if __name__ == "__main__":
    unittest.main()
