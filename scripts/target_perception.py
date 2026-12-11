"""Find the controlled blue box in RGB; estimate XY without scene/pose queries.

This is a color/shape detector for the simulation target, not a general object
model. Known box height and calibrated downward optics supply metric scale.
"""

import math

import numpy as np

from adaptive_coverage import DOWN_OFFSET, DOWN_PITCH
from roi_plan import point_inside


BLUE_BOX_SIZE = (.20, .20, .15)
TARGET_FRAME = 'tello_only/world'


def pixels_to_target_plane(pixels, intrinsics, position, quaternion):
    from depth_navigation import rotation
    fx, fy, cx, cy = intrinsics
    if not np.isfinite(intrinsics).all() or min(fx,fy) <= 0 or not np.isfinite(position).all():
        raise ValueError('Calibração inferior inválida')
    pixels = np.asarray(pixels, dtype=float).reshape(-1,2)
    body = rotation(quaternion)
    c, s = math.cos(DOWN_PITCH), math.sin(DOWN_PITCH)
    basis = body @ np.array([[c,0,s], [0,1,0], [-s,0,c]])
    origin = np.asarray(position) + body @ DOWN_OFFSET
    rays = np.column_stack((np.ones(len(pixels)), -(pixels[:,0]-cx)/fx,
                            -(pixels[:,1]-cy)/fy)) @ basis.T
    if not np.isfinite(rays).all() or np.any(rays[:,2] >= -.1) or origin[2] <= BLUE_BOX_SIZE[2]+.1:
        raise ValueError('Vista inferior não permite localizar o alvo')
    distance = (BLUE_BOX_SIZE[2]-origin[2])/rays[:,2]
    return origin + distance[:,None]*rays


def blue_box_candidates(rgb, intrinsics, position, quaternion):
    import cv2
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError('Detecção do alvo exige RGB uint8')
    hsv = cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (100,120,40), (135,255,255))
    kernel = np.ones((3,3),dtype=np.uint8)
    mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
    contours, _ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    h, w = rgb.shape[:2]
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        x, y, width, height = cv2.boundingRect(contour)
        if area < 35 or area > h*w*.15 or min(width,height) < 5:
            continue
        if x < 3 or y < 3 or x+width > w-3 or y+height > h-3:
            continue  # A clipped blob does not provide an unbiased center.
        rectangle = cv2.minAreaRect(contour)
        a, b = rectangle[1]
        rectangularity = area/max(a*b,1.)
        if min(a,b) < 4 or max(a,b)/min(a,b) > 2 or rectangularity < .70:
            continue
        moments = cv2.moments(contour)
        pixel = (moments['m10']/moments['m00'], moments['m01']/moments['m00'])
        corners = cv2.boxPoints(rectangle)
        try:
            projected = pixels_to_target_plane([pixel,*corners],intrinsics,position,quaternion)
        except ValueError:
            continue
        lengths = np.linalg.norm(np.roll(projected[1:,:2],-1,axis=0)-projected[1:,:2],axis=1)
        if lengths.min() < .10 or lengths.max() > .42:
            continue
        candidates.append({'position_xyz': projected[0].tolist(),
                           'bbox': [int(x),int(y),int(x+width),int(y+height)],
                           'pixel_center': list(pixel), 'rectangularity': float(rectangularity)})
    return candidates


class BlueBoxTracker:
    """Confirm one static target from distinct, consistent camera observations."""
    def __init__(self, polygon=None):
        self.polygon = polygon
        self.pending = None
        self.last_timestamp = None
        self.confirmed = None

    def observe(self, rgb, intrinsics, position, quaternion, timestamp):
        if self.last_timestamp is not None and timestamp <= self.last_timestamp:
            return False
        self.last_timestamp = timestamp
        candidates = blue_box_candidates(rgb,intrinsics,position,quaternion)
        if self.polygon is not None:
            candidates = [c for c in candidates if point_inside(c['position_xyz'][:2],self.polygon)]
        if len(candidates) != 1:
            self.pending = None
            return False
        candidate = candidates[0]
        xy = candidate['position_xyz'][:2]
        if self.confirmed is not None:
            if math.dist(xy,self.confirmed['position_xyz'][:2]) > .35:
                return False
            count = self.confirmed['observations']
            averaged = (np.array(self.confirmed['position_xyz'])*count+candidate['position_xyz'])/(count+1)
            self.confirmed.update(position_xyz=averaged.tolist(), observations=count+1,
                                  last_seen_sim_time=float(timestamp), bbox=candidate['bbox'])
            return True
        if (self.pending is None or timestamp-self.pending['timestamp'] > 3.
                or math.dist(xy,self.pending['position_xyz'][:2]) > .30):
            self.pending = {**candidate,'timestamp':float(timestamp)}
            return False
        averaged = (np.array(self.pending['position_xyz'])+candidate['position_xyz'])/2
        self.confirmed = {'id':'blue_box_1', 'label':'Caixa azul',
                          'position_xyz':averaged.tolist(), 'frame_id':TARGET_FRAME,
                          'uncertainty_m':.20, 'observations':2,
                          'first_seen_sim_time':self.pending['timestamp'],
                          'last_seen_sim_time':float(timestamp), 'bbox':candidate['bbox'],
                          'method':'downward_rgb_blue_color_and_known_height'}
        self.pending = None
        return True

    def payload(self):
        return [dict(self.confirmed)] if self.confirmed is not None else []
