"""Camera-bench acceptance: hidden target -> RGB discovery -> persistent minimap.

Fixture coordinates are used only to position the test camera and score error.
The detector and map get RGB, calibration and the drone's measured pose only.
"""

import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid
import xml.etree.ElementTree as ET

os.environ['GZ_PARTITION'] = 'target-check-'+uuid.uuid4().hex

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from gz.msgs10.pose_pb2 import Pose
from gz.transport13 import Node

from depth_navigation import DEPTH_TOPIC, Navigator, PerceptionLayer
from mission import request
from gazebo_commands import CommandNode
from perception_eval import EvaluationRecorder, summarize
from roi_plan import region_polygon
from yolo_fixture import ROOT, make_world
from yolo_geometry import YoloKnownPillar


def wait_for(predicate, timeout=40):
    deadline = time.monotonic()+timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise RuntimeError('Timed out waiting for RGB or map data')
        time.sleep(.02)


def main():
    output = ROOT / 'artifacts/target-detection'
    output.mkdir(parents=True,exist_ok=True)
    polygon = region_polygon('circle',3.)
    world = make_world(output/'world.sdf',target_polygon=polygon,home=(-7,-5))
    tree = ET.parse(world)
    model = tree.find('./world/model[@name="search_target"]')
    truth = [float(v) for v in model.findtext('pose').split()[:3]]
    model.set('name','unfamiliar_'+uuid.uuid4().hex[:8])
    tree.write(world,encoding='unicode')
    source = YoloKnownPillar(ROOT/'models/yolo_pillar.pt',ROOT/'models/yolo_pillar.json')
    recorder = EvaluationRecorder(output/'observations')
    node, server, fig = None, None, None
    result = {'success':False,'fixture_xy_scoring_only':truth[:2]}
    try:
        with (output/'gazebo.log').open('w') as log:
            server = subprocess.Popen(['gz','sim','-s','-r','--headless-rendering',str(world)],stdout=log,
                                      stderr=subprocess.STDOUT,start_new_session=True)
        node = CommandNode()
        nav = Navigator(node,1.6,(-9,6,-7,6),depth_source=source,recorder=recorder)
        nav.set_target_roi(polygon)
        fig, axes = plt.subplots(1,2,figsize=(13,6))
        ax = axes[1]
        map_node = Node()
        layer = PerceptionLayer(ax,ax.transData,map_node)
        assert not layer.target.get_visible()
        assert not nav.target_tracker.payload()
        assert DEPTH_TOPIC not in nav.observer.subscribed_topics
        wait_for(lambda: nav.observer.count>=3 and nav.observer.ground_intrinsics is not None)
        assert not any('depth_image' in t for t in Node().topic_list())

        def camera(x,y,yaw=0.):
            pose = Pose(name='tello')
            pose.position.x,pose.position.y,pose.position.z = x,y,1.6
            pose.orientation.z,pose.orientation.w = math.sin(yaw/2),math.cos(yaw/2)
            request(node,'set_pose',pose)
            nav.look((x,y,1.6),yaw)

        camera(-7.,-5.)
        assert not nav.target_tracker.payload(), 'Target leaked onto map before being seen'
        yaw = math.atan2(truth[1]-.15,truth[0]-.4)
        camera(truth[0],truth[1],yaw)
        assert not nav.target_tracker.payload(), 'One frame incorrectly confirmed target'
        nav.look((truth[0],truth[1],1.6),yaw)
        assert nav.target_tracker.confirmed is not None, 'Visible helmet was not found'
        camera(truth[0]+.35,truth[1]-.25,yaw+.6)
        wait_for(lambda: layer.latest is not None and layer.latest.get('targets') and
                 layer.latest['targets'][0]['observations'] >= nav.target_tracker.confirmed['observations'])
        layer.update()
        assert layer.target.get_visible()
        target = dict(nav.target_tracker.confirmed)
        error = math.dist(target['position_xyz'][:2],truth[:2])
        assert error <= .20, f'Target position error {error} exceeds displayed uncertainty'
        np.testing.assert_allclose(layer.target.get_offsets(),[target['position_xyz'][:2]])
        _, _, rgb = nav.observer.ground_view()
        axes[0].imshow(rgb)
        x1,y1,x2,y2 = target['bbox']
        axes[0].add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor='deepskyblue',linewidth=2))
        axes[0].set_title('Victim marker found in downward RGB')
        axes[0].axis('off')
        boundary = [*polygon,polygon[0]]
        ax.plot(*np.array(boundary).T,':',color='seagreen')
        ax.set(xlim=(-3.5,3.5),ylim=(-3.5,3.5),xlabel='World X (m)',ylabel='World Y (m)',
               title='Minimap after visual confirmation',aspect='equal')
        ax.grid(alpha=.25)
        fig.tight_layout();fig.savefig(output/'result.png',dpi=150)

        camera(-7.,-5.)
        layer.update()
        assert nav.target_tracker.confirmed == target
        assert layer.target.get_visible(), 'Found target disappeared after leaving camera view'
        result.update(success=True,estimated_target=target,xy_error_m=error,
                      hidden_before_detection=True,persistent_after_leaving=True,
                      source_subscriptions=nav.observer.subscribed_topics)
        print(f'PASS: RGB target confirmed, minimap marker shown and retained; XY error {error:.3f} m',flush=True)
    except Exception as error:
        result['error'] = str(error)
        raise
    finally:
        recorder.close()
        result['recording_summary'] = summarize(output/'observations')
        (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        if fig is not None:
            plt.close(fig)
        if node is not None:
            node.close()
        if server is not None and server.poll() is None:
            os.killpg(server.pid,signal.SIGTERM)
            try:
                server.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid,signal.SIGKILL);server.wait()


if __name__ == '__main__':
    main()
