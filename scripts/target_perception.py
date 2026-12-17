"""Locate simulated people from downward RGB. Never query model poses or spawn data."""
import math
from pathlib import Path

import numpy as np

from adaptive_coverage import DOWN_OFFSET, DOWN_PITCH
from roi_plan import point_inside

HELMET_RADIUS = .115
TARGET_FRAME = 'tello_only/world'


def downward_rays(pixels, intrinsics, position, quaternion):
    from depth_navigation import rotation
    fx, fy, cx, cy = intrinsics
    if not np.isfinite(intrinsics).all() or min(fx,fy) <= 0 or not np.isfinite(position).all():
        raise ValueError('Calibração inferior inválida')
    body = rotation(quaternion)
    c, s = math.cos(DOWN_PITCH), math.sin(DOWN_PITCH)
    basis = body @ np.array([[c,0,s], [0,1,0], [-s,0,c]])
    origin = np.asarray(position) + body @ DOWN_OFFSET
    pixels = np.asarray(pixels, dtype=float).reshape(-1,2)
    rays = np.column_stack((np.ones(len(pixels)), -(pixels[:,0]-cx)/fx,
                            -(pixels[:,1]-cy)/fy)) @ basis.T
    if not np.isfinite(rays).all() or np.any(rays[:,2] >= -.1) or origin[2] <= .1:
        raise ValueError('Vista inferior não permite localizar o alvo')
    return origin, rays


def pixels_to_target_plane(pixels, intrinsics, position, quaternion):
    origin, rays = downward_rays(pixels, intrinsics, position, quaternion)
    return origin - (origin[2]/rays[:,2])[:,None]*rays


def helmet_candidates(rgb, intrinsics, position, quaternion):
    """Controlled marker baseline. Estimate the sphere from the cone of tangent rays."""
    import cv2
    mask = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), (138,85,45), (172,255,255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    h,w = mask.shape
    for contour in contours:
        x,y,a,b = cv2.boundingRect(contour)
        if min(x,y,w-x-a,h-y-b) < 3 or min(a,b) < 10:
            continue
        area = cv2.contourArea(contour)
        if not .64 < area/(a*b) < .89 or max(a,b)/min(a,b) > 1.55:
            continue
        origin, rays = downward_rays(contour[:,0], intrinsics, position, quaternion)
        rays /= np.linalg.norm(rays,axis=1,keepdims=True)
        center = rays.mean(axis=0)
        centered = rays-center
        _, vectors = np.linalg.eigh(centered.T @ centered)
        axis = vectors[:,0]
        if axis @ center < 0:
            axis = -axis
        angle = np.arccos(np.clip(rays @ axis,-1,1))
        if angle.std() > .12*angle.mean():
            continue
        distance = HELMET_RADIUS / math.sin(float(angle.mean()))
        point = origin + distance*axis
        if -.15 < point[2] < 1.95:
            yield dict(position_xyz=[float(point[0]),float(point[1]),0.],
                       bbox=[x,y,x+a,y+b], method='rgb_helmet_sphere')


class PersonDetector:
    """Optional learned baseline, independent of marker segmentation."""
    def __init__(self, weights):
        from ultralytics import YOLO
        self.model = YOLO(str(Path(weights).resolve(strict=True)))
        if self.model.names[0] not in ('person', 'human'):
            raise ValueError('Esperado detector de pessoas com classe zero person ou human')

    def __call__(self, rgb, intrinsics, position, quaternion):
        h,w = rgb.shape[:2]
        result = self.model.predict(rgb[:,:,::-1].copy(), imgsz=640, classes=[0],
                                    conf=.25, iou=.5, verbose=False)[0]
        for x,y,x2,y2 in result.boxes.xyxy.cpu().tolist():
            if min(x,y,w-x2,h-y2)<3:
                continue
            # Approximation for a prone person on a flat surface.
            xy = pixels_to_target_plane([((x+x2)/2,(y+y2)/2)],intrinsics,position,quaternion)[0]
            yield dict(position_xyz=xy.tolist(), bbox=[x,y,x2,y2], method='yolo_person_ground_center')


class VictimTracker:
    """One-to-one association over independent exposures. Keep confirmed tracks."""
    def __init__(self, polygon=None, detector=helmet_candidates):
        self.polygon = polygon
        self.detector = detector
        self.pending = []
        self.last_timestamp = None
        self.tracks = []
        self.updates = []

    @property
    def confirmed(self):
        return self.tracks[0] if self.tracks else None

    def observe(self, rgb, intrinsics, position, quaternion, timestamp):
        self.updates = []
        if self.last_timestamp is not None and timestamp <= self.last_timestamp:
            return False
        self.last_timestamp = timestamp
        pending = []
        used = set()
        for candidate in self.detector(rgb, intrinsics, position, quaternion):
            xy = candidate['position_xyz'][:2]
            if self.polygon is not None and not point_inside(xy, self.polygon):
                continue
            distance = lambda t: math.dist(xy,t['position_xyz'][:2])
            target = min(self.tracks, key=distance, default=None)
            if target is None or distance(target) > .35:
                match = min(self.pending, key=distance, default=None)
                if match is None or distance(match) > .30 or timestamp-match['first_seen_sim_time'] > 3:
                    pending.append(dict(candidate, first_seen_sim_time=float(timestamp), observations=1))
                    continue
                self.pending.remove(match)
                target = dict(match, id=f'victim_{len(self.tracks)+1}', label='Possível vítima',
                              frame_id=TARGET_FRAME, uncertainty_m=.20)
                self.tracks.append(target)
            if target['id'] in used:
                continue
            used.add(target['id'])
            n = target['observations']
            average = (np.asarray(target['position_xyz'])*n + candidate['position_xyz'])/(n+1)
            target.update(position_xyz=average.tolist(), observations=n+1,
                          last_seen_sim_time=float(timestamp), bbox=candidate['bbox'])
            self.updates.append(target)
        self.pending = pending
        return bool(self.updates)

    def payload(self):
        return [dict(t) for t in self.tracks]
