"""Capture independent Gazebo RGB exposures; replay on the host without Gazebo."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from types import SimpleNamespace
import uuid
import xml.etree.ElementTree as ET

import numpy as np

from coverage_plan import SCENES
from target_perception import VictimTracker, PersonDetector
from roi_plan import region_polygon
from perception_scenarios import write_png
from yolo_fixture import ROOT, make_world

OUTPUT = ROOT/'artifacts/victim-scenes'


def capture(scene):
    os.environ['GZ_PARTITION'] = 'victim-'+uuid.uuid4().hex
    from depth_navigation import DepthObserver
    from gazebo_commands import CommandNode
    from gz.msgs10.pose_pb2 import Pose
    from mission import request
    OUTPUT.mkdir(parents=True, exist_ok=True)
    world = make_world(OUTPUT/(scene+'.sdf'), target_polygon=region_polygon('circle',3),
                       home=(-7,-5), scene=scene, rng=random.Random(17))
    truth = [[float(v) for v in m.findtext('pose').split()[:2]] for m in ET.parse(world).findall('world/model')
             if m.get('name').startswith('search_target')]
    height = {'standing':2.5, 'tree':1.9}.get(scene,1.6)
    with (OUTPUT/(scene+'.log')).open('w') as log:
        server = subprocess.Popen(['gz','sim','-s','-r','--headless-rendering',str(world)],
                                  stdout=log, stderr=subprocess.STDOUT)
        node = CommandNode()
        try:
            observer = DepthObserver(node, source=SimpleNamespace(name='rgb'))
            observer.enable_ground()
            start = time.monotonic()
            while observer.count < 3:
                if time.monotonic()-start > 50 or server.poll() is not None:
                    raise RuntimeError(f'{scene}: no camera')
                time.sleep(.05)
            # Include the strongly off-axis seated view and a second pass over the head.
            views = truth*2 if scene=='seated' else truth
            for i,(x,y) in enumerate(views or [(0.,0.)]):
                # Truth only for camera placement and scoring. Two distinct frames per view.
                pose = Pose(name='tello')
                position = (x+(0. if scene=='standing' or (scene=='seated' and i) else .35), y, height)
                pose.position.x,pose.position.y,pose.position.z = position
                pose.orientation.w = 1.
                request(node, 'set_pose', pose)
                deadline = time.monotonic()+20
                while time.monotonic()<deadline:
                    with observer.lock:
                        samples, poses = list(observer.ground_frames), list(observer.poses)
                        calibration = observer.ground_intrinsics
                    if len(samples)>=5 and poses and calibration:
                        stamp, pos, q = min(poses,key=lambda p:abs(p[0]-samples[-5][0]))
                        if math.dist(pos,position)<.01 and abs(stamp-samples[-5][0])<.05:
                            np.savez_compressed(OUTPUT/f'{scene}-{i}.npz', frames=[v[2] for v in samples[-2:]],
                                                timestamps=[v[0] for v in samples[-2:]], position=pos, quaternion=q,
                                                intrinsics=calibration, truth=truth)
                            break
                    time.sleep(.03)
                else:
                    raise RuntimeError('No synchronized view')
        finally:
            node.close()
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def replay(weights):
    detector = PersonDetector(weights) if weights else None
    results = {}
    for scene in SCENES:
        tracker = VictimTracker(detector=detector) if detector else VictimTracker()
        first_view = 0
        for i in range(2 if scene in ('multiple','seated') else 1):
            with np.load(OUTPUT/f'{scene}-{i}.npz') as data:
                write_png(OUTPUT/f'{scene}-{i}.png', data['frames'][0])
                for frame,stamp in zip(data['frames'], data['timestamps']):
                    tracker.observe(frame,data['intrinsics'],data['position'],data['quaternion'],stamp)
                truth = data['truth']
                if i == 0:
                    first_view = len(tracker.tracks)
        predictions = [p['position_xyz'][:2] for p in tracker.payload()]
        distances = [min((math.dist(p,t) for p in predictions), default=None) for t in truth]
        results[scene] = dict(expected=len(truth), first_view=first_view, tracks=len(predictions), nearest_error_m=distances)
    print(json.dumps(results, indent=2))
    (OUTPUT/((weights.stem if weights else 'helmet')+'.json')).write_text(json.dumps(results,indent=2))
    if not weights:
        assert all(r['expected']==r['tracks'] and all(d is not None and d<=.20 for d in r['nearest_error_m'])
                   for r in results.values())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',action='store_true')
    parser.add_argument('--scene',choices=SCENES)
    parser.add_argument('--weights',type=Path)
    args = parser.parse_args()
    if args.scene:
        capture(args.scene)
    elif args.capture:
        for scene in SCENES:
            print(scene,flush=True)
            subprocess.run([sys.executable,__file__,'--scene',scene],check=True)
    else:
        replay(args.weights)
