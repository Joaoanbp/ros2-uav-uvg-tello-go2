"""Visual confirmation, metric localization and a detection-gated map marker."""

import importlib.util
import json
import math
import threading
import time
import unittest
from unittest.mock import Mock

import numpy as np

from target_perception import BlueBoxTracker, blue_box_candidates, pixels_to_target_plane


CALIBRATION = (381.36,381.36,320.,240.)


@unittest.skipUnless(importlib.util.find_spec('cv2'), 'OpenCV is available in robotics')
class TargetTests(unittest.TestCase):
    def frame(self, center=(320,240), size=54, color=(5,30,240)):
        rgb = np.full((480,640,3),110,dtype=np.uint8)
        x,y = center
        rgb[y-size//2:y+size//2,x-size//2:x+size//2] = color
        return rgb

    def test_known_height_projection_respects_own_pose_and_yaw(self):
        for yaw in (0.,.7,math.pi/2,-2.):
            q = (0,0,math.sin(yaw/2),math.cos(yaw/2))
            p = pixels_to_target_plane([(320,240),(360,240)], CALIBRATION,(2,-1,1.6),q)
            np.testing.assert_allclose(p[0],[2,-1,.15],atol=1e-7)
            delta = np.array([0,-40*(1.6-.025-.15)/381.36])
            expected = [math.cos(yaw)*delta[0]-math.sin(yaw)*delta[1],
                        math.sin(yaw)*delta[0]+math.cos(yaw)*delta[1]]
            np.testing.assert_allclose(p[1,:2]-p[0,:2],expected,atol=1e-7)

    def test_confirmation_requires_two_distinct_frames_and_persists_after_leaving(self):
        tracker = BlueBoxTracker([(-3,-3),(3,-3),(3,3),(-3,3)])
        view = (CALIBRATION,(1,2,1.6),(0,0,0,1))
        self.assertEqual(tracker.payload(),[])
        self.assertFalse(tracker.observe(self.frame(),*view,1.))
        self.assertFalse(tracker.observe(self.frame(),*view,1.))
        self.assertEqual(tracker.payload(),[])
        self.assertTrue(tracker.observe(self.frame(),*view,1.2))
        self.assertEqual(tracker.confirmed['observations'],2)
        np.testing.assert_allclose(tracker.confirmed['position_xyz'],[1,2,.15],atol=.01)
        confirmed = tracker.payload()
        self.assertFalse(tracker.observe(self.frame(color=(100,100,100)),*view,1.4))
        self.assertEqual(tracker.payload(),confirmed)

    def test_red_clipped_tiny_and_oversized_blobs_do_not_create_markers(self):
        for frame in (self.frame(color=(240,30,5)),self.frame(center=(20,240),size=54),
                      self.frame(size=4),self.frame(size=200)):
            tracker = BlueBoxTracker()
            for timestamp in (1.,1.2):
                tracker.observe(frame,CALIBRATION,(0,0,1.6),(0,0,0,1),timestamp)
            self.assertEqual(tracker.payload(),[])

    def test_ambiguous_blue_objects_and_outside_roi_are_not_confirmed(self):
        rgb = self.frame(center=(240,240))
        rgb[213:267,373:427] = (5,30,240)
        tracker = BlueBoxTracker()
        for timestamp in (1.,1.2):
            tracker.observe(rgb,CALIBRATION,(0,0,1.6),(0,0,0,1),timestamp)
        self.assertEqual(tracker.payload(),[])
        tracker = BlueBoxTracker([(2,2),(3,2),(3,3),(2,3)])
        for timestamp in (1.,1.2):
            tracker.observe(self.frame(),CALIBRATION,(0,0,1.6),(0,0,0,1),timestamp)
        self.assertEqual(tracker.payload(),[])


class TargetMapTests(unittest.TestCase):
    def test_marker_is_hidden_until_detection_and_uses_shared_map_transform(self):
        try:
            import matplotlib
            matplotlib.use('Agg')
            from matplotlib import pyplot as plt
            from matplotlib.transforms import Affine2D
        except ImportError:
            self.skipTest('Matplotlib is available in robotics')
        from depth_navigation import PerceptionLayer
        from types import ModuleType
        from unittest.mock import patch
        from types import SimpleNamespace
        module = ModuleType('gz.msgs10.stringmsg_pb2')
        module.StringMsg = object
        with patch.dict('sys.modules',{'gz.msgs10.stringmsg_pb2':module}):
            fig, ax = plt.subplots()
            transform = Affine2D().rotate_deg(-90)+ax.transData
            layer = PerceptionLayer(ax,transform,SimpleNamespace(subscribe=Mock(return_value=True)))
            self.assertFalse(layer.target.get_visible())
            payload = {'source':'rgb_yolo_known_pillar','voxels':[],'route':[],'replans':0,'state':'test'}
            layer.receive(SimpleNamespace(data=json.dumps(payload)));layer.update()
            self.assertFalse(layer.target.get_visible())
            payload['targets'] = [{'position_xyz':[1,2,.15],'uncertainty_m':.2}]
            layer.receive(SimpleNamespace(data=json.dumps(payload)));layer.update()
            self.assertTrue(layer.target.get_visible())
            np.testing.assert_array_equal(layer.target.get_offsets(),[[1,2]])
            np.testing.assert_allclose(layer.target.get_offset_transform().transform([[1,2]]),
                                       transform.transform([[1,2]]))
            self.assertIn('X 1.00 m',layer.target_label.get_text())
            fig.canvas.draw()
            plt.close(fig)


if __name__ == '__main__':
    unittest.main()
