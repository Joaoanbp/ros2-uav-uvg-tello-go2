"""Physical SDK test behavior with fake transports; no aircraft connection."""

from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import tello_real


class PhysicalTelloTests(unittest.TestCase):
    def clock(self):
        clock = SimpleNamespace(now=0.)

        def sleep(seconds):
            clock.now += seconds

        return clock, sleep

    def test_probe_uses_sdk_and_telemetry_without_motion(self):
        module = ModuleType('djitellopy')
        drone = Mock()
        drone.get_current_state.side_effect = lambda: {'bat': 80, 'h': 0}
        drone.query_sdk_version.return_value = '20'
        module.Tello = Mock(return_value=drone)
        with patch.dict(sys.modules, {'djitellopy': module}), patch('builtins.print'):
            tello_real.main(['probe'])
        module.Tello.assert_called_once_with(host='192.168.10.1', retry_count=1)
        drone.connect.assert_called_once_with()
        drone.query_sdk_version.assert_called_once_with()
        drone.takeoff.assert_not_called()
        drone.send_rc_control.assert_not_called()
        drone.end.assert_called_once_with()

    def test_video_keeps_only_the_latest_decoded_frame(self):
        video = tello_real.LatestVideo()
        for frame in range(100):
            video.publish(frame)
        number, timestamp, frame = video.latest()
        self.assertEqual((number, frame), (100, 99))
        self.assertGreater(timestamp, 0)

    def test_view_never_takes_off_or_reprocesses_a_frozen_frame(self):
        clock, sleep = self.clock()
        cv2 = ModuleType('cv2')
        video = Mock(error=None)
        video.latest.return_value = (1, 0., object())
        args = SimpleNamespace(no_display=True, seconds=.02, imgsz=320, device='cpu')
        detector, drone = Mock(), Mock()
        detector.predict.return_value = [SimpleNamespace(boxes=[])]
        with patch.dict(sys.modules, {'cv2': cv2}), \
                patch('tello_real.LatestVideo', return_value=video), \
                patch('tello_real.time.monotonic', side_effect=lambda: clock.now), \
                patch('tello_real.time.sleep', side_effect=sleep):
            tello_real.view(drone, args, detector)
        detector.predict.assert_called_once()
        drone.streamon.assert_called_once_with()
        drone.streamoff.assert_called_once_with()
        drone.takeoff.assert_not_called()
        drone.send_rc_control.assert_not_called()
        video.close.assert_called_once_with()

    def test_stale_video_ends_the_viewer_and_cleans_up(self):
        clock, sleep = self.clock()
        cv2 = ModuleType('cv2')
        video = Mock(error=None)
        video.latest.return_value = (1, 0., object())
        args = SimpleNamespace(no_display=True, seconds=5., imgsz=320, device='cpu')
        drone = Mock()
        with patch.dict(sys.modules, {'cv2': cv2}), \
                patch('tello_real.LatestVideo', return_value=video), \
                patch('tello_real.time.monotonic', side_effect=lambda: clock.now), \
                patch('tello_real.time.sleep', side_effect=sleep):
            with self.assertRaisesRegex(RuntimeError, 'stale'):
                tello_real.view(drone, args, None)
        drone.streamoff.assert_called_once_with()
        video.close.assert_called_once_with()
        drone.takeoff.assert_not_called()

    def test_takeoff_timeout_still_requests_landing(self):
        drone = Mock()
        drone.takeoff.side_effect = TimeoutError('takeoff acknowledgement lost')
        with patch('tello_real.wait_for_fresh_state', return_value={'bat': 80, 'h': 0}):
            with self.assertRaises(TimeoutError):
                tello_real.hover(drone, 5)
        drone.land.assert_called_once_with()
        drone.takeoff.assert_called_once_with()

    def test_hover_has_no_translation_and_lands(self):
        clock, sleep = self.clock()
        drone = Mock()
        drone.get_current_state.side_effect = lambda: {'bat': 80, 'h': 80}
        with patch('tello_real.wait_for_fresh_state', return_value={'bat': 80, 'h': 0}), \
                patch('tello_real.time.monotonic', side_effect=lambda: clock.now), \
                patch('tello_real.time.sleep', side_effect=sleep):
            tello_real.hover(drone, .3)
        self.assertTrue(drone.send_rc_control.called)
        for call in drone.send_rc_control.call_args_list:
            self.assertEqual(call.args, (0, 0, 0, 0))
        drone.land.assert_called_once_with()

    def test_lost_telemetry_aborts_hover_and_lands(self):
        clock, sleep = self.clock()
        drone = Mock()
        drone.get_current_state.return_value = {'bat': 80, 'h': 80}
        with patch('tello_real.wait_for_fresh_state', return_value={'bat': 80, 'h': 0}), \
                patch('tello_real.time.monotonic', side_effect=lambda: clock.now), \
                patch('tello_real.time.sleep', side_effect=sleep):
            with self.assertRaisesRegex(RuntimeError, 'Telemetry stopped'):
                tello_real.hover(drone, 5.)
        drone.land.assert_called_once_with()

    def test_low_battery_blocks_takeoff(self):
        drone = Mock()
        with patch('tello_real.wait_for_fresh_state', return_value={'bat': 10, 'h': 0}):
            with self.assertRaisesRegex(RuntimeError, '30%'):
                tello_real.hover(drone, 5)
        drone.takeoff.assert_not_called()

    def test_no_telemetry_has_a_bounded_timeout(self):
        clock, sleep = self.clock()
        drone = Mock()
        drone.get_current_state.return_value = {}
        with patch('tello_real.time.monotonic', side_effect=lambda: clock.now), \
                patch('tello_real.time.sleep', side_effect=sleep):
            with self.assertRaisesRegex(RuntimeError, 'No fresh telemetry'):
                tello_real.wait_for_fresh_state(drone, timeout=.2)

    def test_missing_weights_fail_before_opening_an_sdk_connection(self):
        module = ModuleType('djitellopy')
        module.Tello = Mock()
        with patch.dict(sys.modules, {'djitellopy': module}), patch.object(Path, 'is_file', return_value=False):
            with self.assertRaises(FileNotFoundError):
                tello_real.main(['view', '--model', 'missing.pt'])
        module.Tello.assert_not_called()


if __name__ == '__main__':
    unittest.main()
