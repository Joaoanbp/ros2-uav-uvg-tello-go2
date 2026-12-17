"""Visual confirmation, metric localization and a detection-gated map marker."""

import importlib.util
import json
import math
import threading
import time
import unittest
from unittest.mock import Mock

import numpy as np

from target_perception import VictimTracker, pixels_to_target_plane


CALIBRATION = (381.36,381.36,320.,240.)


@unittest.skipUnless(importlib.util.find_spec('cv2'), 'OpenCV is available in robotics')
class TargetTests(unittest.TestCase):
    def frame(self, center=(320,240), size=54, color=(240,10,165)):
        rgb = np.full((480,640,3),110,dtype=np.uint8)
        import cv2
        cv2.circle(rgb, center, size//2, color, -1)
        return rgb

    def test_ground_projection_respects_own_pose_and_yaw(self):
        for yaw in (0.,.7,math.pi/2,-2.):
            q = (0,0,math.sin(yaw/2),math.cos(yaw/2))
            p = pixels_to_target_plane([(320,240),(360,240)], CALIBRATION,(2,-1,1.6),q)
            np.testing.assert_allclose(p[0],[2,-1,0],atol=1e-7)
            delta = np.array([0,-40*(1.6-.025)/381.36])
            expected = [math.cos(yaw)*delta[0]-math.sin(yaw)*delta[1],
                        math.sin(yaw)*delta[0]+math.cos(yaw)*delta[1]]
            np.testing.assert_allclose(p[1,:2]-p[0,:2],expected,atol=1e-7)

    def test_confirmation_requires_two_distinct_frames_and_persists_after_leaving(self):
        tracker = VictimTracker([(-3,-3),(3,-3),(3,3),(-3,3)])
        view = (CALIBRATION,(1,2,1.6),(0,0,0,1))
        self.assertEqual(tracker.payload(),[])
        self.assertFalse(tracker.observe(self.frame(),*view,1.))
        self.assertFalse(tracker.observe(self.frame(),*view,1.))
        self.assertEqual(tracker.payload(),[])
        self.assertTrue(tracker.observe(self.frame(),*view,1.2))
        self.assertEqual(tracker.confirmed['observations'],2)
        np.testing.assert_allclose(tracker.confirmed['position_xyz'],[1,2,0],atol=.01)
        confirmed = tracker.payload()
        self.assertFalse(tracker.observe(self.frame(color=(100,100,100)),*view,1.4))
        self.assertEqual(tracker.payload(),confirmed)

    def test_red_clipped_tiny_and_oversized_blobs_do_not_create_markers(self):
        for frame in (self.frame(color=(240,30,5)),self.frame(center=(20,240),size=54),
                      self.frame(size=4),self.frame(size=500)):
            tracker = VictimTracker()
            for timestamp in (1.,1.2):
                tracker.observe(frame,CALIBRATION,(0,0,1.6),(0,0,0,1),timestamp)
            self.assertEqual(tracker.payload(),[])

    def test_multiple_markers_and_outside_roi(self):
        rgb = self.frame(center=(185,240))
        rgb[:,320:] = self.frame(center=(455,240))[:,320:]
        tracker = VictimTracker()
        for timestamp in (1.,1.2):
            tracker.observe(rgb,CALIBRATION,(0,0,1.6),(0,0,0,1),timestamp)
        self.assertEqual(len(tracker.payload()),2)
        tracker = VictimTracker([(2,2),(3,2),(3,3),(2,3)])
        for timestamp in (1.,1.2):
            tracker.observe(self.frame(),CALIBRATION,(0,0,1.6),(0,0,0,1),timestamp)
        self.assertEqual(tracker.payload(),[])


    def test_sard_matching_and_delta_table(self):
        from evaluate_sard import fixed_metrics, write_delta
        from pathlib import Path
        import tempfile
        truth = {'a': np.array([[0,0,32,32],[100,100,196,196]]), 'b': np.empty((0,4))}
        raw = {'a':[dict(bbox=[0,0,32,32],score=.25)]*2 + [dict(bbox=[100,100,96,96],score=.24)],
               'b':[dict(bbox=[0,0,2,2],score=.9)]}
        result = fixed_metrics(truth,raw)
        self.assertEqual((result['tp'],result['fp'],result['fn'],result['empty_with_detection']), (1,2,1,1))
        self.assertEqual(result['total_by_size'],[0,1,1])
        ref = dict(fixed=dict(result,tp=366,fn=366), map50=.25, map90=.1, map50_95=.2)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'delta.tex'
            write_delta(ref,dict(baseline=dict(ref,map50=.35)),path)
            self.assertIn('mAP@50 & 25,00 & 35,00 & +10,00',path.read_text())


class SceneTests(unittest.TestCase):
    def test_all_scene_variants_and_clearance(self):
        from coverage_plan import SCENES
        from yolo_fixture import make_world
        from roi_plan import region_polygon, point_inside
        import tempfile, random, xml.etree.ElementTree as ET
        from pathlib import Path
        polygon = region_polygon('circle',3)
        with tempfile.TemporaryDirectory() as directory:
            for scene in SCENES:
                path = make_world(Path(directory)/'world.sdf',target_polygon=polygon,scene=scene,
                                  home=(-7,-5),rng=random.Random(17))
                models = [m for m in ET.parse(path).findall('world/model') if m.get('name').startswith('search_target')]
                self.assertEqual(len(models), 0 if scene=='empty' else 2 if scene=='multiple' else 1)
                for model in models:
                    self.assertTrue(point_inside(list(map(float, model.findtext('pose').split()[:2])),polygon))
                    names = {v.get('name') for v in model.findall('.//visual')}
                    self.assertTrue({'helmet','leftHand','rightShoe','torso'} <= names)
                    self.assertEqual('rubble' in names, scene=='occluded')
                    self.assertEqual('foliage' in names, scene=='tree')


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
            payload['targets'] = [{'position_xyz':[1,2,0],'uncertainty_m':.2}]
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
