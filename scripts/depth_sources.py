"""Depth sources for the front camera. Reference depth is never an RGB input."""

from pathlib import Path

import numpy as np


class MetricIndoorDepth:
    """Depth Anything V2 Small, Hypersim metric checkpoint, run offboard."""

    name = 'rgb_depth_anything_v2_indoor_small'
    # The controlled fixture suite fails distance and missed-obstacle criteria.
    # Image quality and voxel-growth heuristics cannot certify model confidence.
    navigation_ready = False

    def __init__(self, repository, checkpoint, device='cpu', input_size=252, cpu_threads=4):
        import sys

        repository = Path(repository).expanduser().resolve()
        checkpoint = Path(checkpoint).expanduser().resolve()
        if not (repository / 'metric_depth/depth_anything_v2/dpt.py').is_file():
            raise FileNotFoundError(f'Depth Anything V2 metric_depth missing: {repository}')
        if not checkpoint.is_file():
            raise FileNotFoundError(f'Indoor metric checkpoint missing: {checkpoint}')
        import torch
        if device == 'cpu':
            torch.set_num_threads(cpu_threads)
        sys.path.insert(0, str(repository / 'metric_depth'))
        from depth_anything_v2.dpt import DepthAnythingV2

        self.device = device
        self.input_size = input_size
        self.cpu_threads = cpu_threads
        self.checkpoint = str(checkpoint)
        self.model = DepthAnythingV2(encoder='vits', features=64,
                                    out_channels=[48, 96, 192, 384], max_depth=20)
        weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.model.load_state_dict(weights)
        self.model = self.model.to(device).eval()

    def infer(self, rgb):
        import torch
        import torch.nn.functional as functional

        with torch.inference_mode():
            # Same transforms as upstream image2tensor, with explicit device.
            # Upstream infer_image chooses a device globally, ignoring --depth-device.
            from depth_anything_v2.util.transform import Resize, NormalizeImage, PrepareForNet
            import cv2
            sample = {'image': rgb.astype(np.float32) / 255.}
            sample = Resize(self.input_size, self.input_size, resize_target=False,
                            keep_aspect_ratio=True, ensure_multiple_of=14,
                            resize_method='lower_bound', image_interpolation_method=cv2.INTER_CUBIC)(sample)
            sample = NormalizeImage(mean=[.485, .456, .406], std=[.229, .224, .225])(sample)
            sample = PrepareForNet()(sample)
            tensor = torch.from_numpy(sample['image']).unsqueeze(0).to(self.device)
            depth = self.model(tensor)
            depth = functional.interpolate(depth[:, None], rgb.shape[:2], mode='bilinear',
                                           align_corners=True)[0, 0].cpu().numpy()
        return np.asarray(depth, dtype=np.float32)


class GazeboDepth:
    name = 'gazebo_depth_baseline'
    navigation_ready = True

    def infer(self, depth):
        return depth


def validate_estimate(depth, shape, elapsed, *, max_delay=.75):
    """Fail closed on missing, stale, malformed or nonmetric-looking output."""
    depth = np.asarray(depth)
    if depth.shape != shape or depth.dtype.kind != 'f':
        raise RuntimeError('Profundidade estimada com tamanho ou tipo inválido; drone parado')
    valid = np.isfinite(depth) & (depth > .08) & (depth < 20)
    if valid.mean() < .90:
        raise RuntimeError('Profundidade estimada incompleta; drone parado')
    if elapsed > max_delay:
        raise RuntimeError('Estimativa de profundidade atrasada; drone parado')
    return depth


def quality_from_rgb(rgb):
    """Simple observable warning, not a calibrated model confidence score."""
    gray = np.mean(rgb.astype(np.float32), axis=2)
    horizontal = np.abs(np.diff(gray, axis=1)).mean() if gray.shape[1] > 1 else 0.
    vertical = np.abs(np.diff(gray, axis=0)).mean() if gray.shape[0] > 1 else 0.
    return {'luma_mean': float(gray.mean()), 'luma_std': float(gray.std()),
            'saturated_fraction': float(((gray < 8) | (gray > 247)).mean()),
            'mean_image_gradient': float((horizontal+vertical)/2)}


class Yolo26Depth:
    """Official static YOLO26n-depth ONNX export. Input is RGB, output is meters."""
    name = 'yolo26n_depth'
    navigation_ready = False

    def __init__(self, checkpoint, threads=4):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        self.session = ort.InferenceSession(str(checkpoint), options, providers=['CPUExecutionProvider'])
        image, = self.session.get_inputs()
        output, = self.session.get_outputs()
        if (self.session.get_modelmeta().custom_metadata_map.get('task') != 'depth'
                or image.shape != [1, 3, 768, 768] or output.shape != [1, 1, 768, 768]):
            raise ValueError('Expected YOLO26n-depth ONNX 768x768, batch 1')
        self.input_name = image.name
        self.grid = None

    def infer(self, rgb):
        import cv2
        h, w = rgb.shape[:2]
        # Ultralytics depth uses scale_fill, no letterboxing. Restore aligned corners.
        image = cv2.resize(rgb, (768, 768), interpolation=cv2.INTER_LINEAR)
        tensor = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)
        tensor /= 255.
        depth = self.session.run(None, {self.input_name: tensor})[0][0, 0]
        if self.grid is None or self.grid[0].shape != (h, w):
            self.grid = np.meshgrid(np.linspace(0, 767, w, dtype=np.float32),
                                    np.linspace(0, 767, h, dtype=np.float32))
        return cv2.remap(depth, *self.grid, interpolation=cv2.INTER_LINEAR)


def camera_rays(u, v, intrinsics, position, quaternion):
    """World origin and rays parameterized by axial camera depth."""
    from depth_navigation import CAMERA_OFFSET, CAMERA_PITCH, rotation
    fx, fy, cx, cy = intrinsics
    rays = np.stack((np.ones_like(u), -(u-cx)/fx, -(v-cy)/fy), axis=-1)
    c, s = np.cos(CAMERA_PITCH), np.sin(CAMERA_PITCH)
    pitch = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    rot = rotation(quaternion)
    rays = rays @ pitch.T @ rot.T
    return CAMERA_OFFSET @ rot.T + np.asarray(position), rays


def flow_depth(first, second, poses):
    """Sparse Lucas-Kanade tracks with metric scale from simulated poses."""
    import cv2

    a, b = (cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) for image in (first, second))
    points = cv2.goodFeaturesToTrack(a, 500, .01, 8)
    if points is None:
        return 0, np.empty((0, 2), dtype=int), np.empty(0)
    next_points, forward, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(b, a, next_points, None)
    keep = (forward & reverse).ravel().astype(bool)
    keep &= np.linalg.norm((back - points)[:, 0], axis=1) < 1
    keep &= ((next_points[:, 0] >= 0) & (next_points[:, 0] < a.shape[::-1])).all(axis=1)
    pixels = points[keep, 0].astype(int)
    (o1, r1), (o2, r2) = [
        camera_rays(*uv.T, pose['intrinsics'], pose['pose_xyz'], pose['pose_xyzw'])
        for uv, pose in zip((pixels, next_points[keep, 0]), poses)
    ]
    # Solve o1 + z1*r1 = o2 + z2*r2, rejecting poorly constrained intersections.
    system = np.stack((r1, -r2), axis=-1)
    depths = np.linalg.pinv(system) @ (o2 - o1)
    residual = np.linalg.norm((system @ depths[..., None])[..., 0] - (o2 - o1), axis=1)
    valid = (np.linalg.cond(system) < 100) & (depths > 0).all(axis=1) & (residual < .03)
    return len(points), pixels[valid], depths[valid, 0]


def fuse_depth(dense, pixels, depths):
    """Estimate one robust scale from sparse triangulation. Return scale=None on fallback."""
    values = dense[pixels[:, 1], pixels[:, 0]]
    good = (np.isfinite(values) & (values > .08) & (values < 20)
            & np.isfinite(depths) & (depths > .08) & (depths < 20))
    if good.sum() < 8:
        return dense, None
    ratios = np.log(depths[good] / values[good])
    center = np.median(ratios)
    # Reject inconsistent geometry and limit the influence of a single pair.
    if np.median(abs(ratios - center)) > .20 or abs(center) > np.log(2.):
        return dense, None
    scale = float(np.exp(center))
    return dense * scale, scale


def pair_depth(mode, previous, current, poses, model=None):
    """Estimate current axial Z from RGB and calibrated poses, never reference depth."""
    if mode == 'yolo26':
        return model.infer(current), {}
    if mode not in ('flow', 'fusion'):
        raise ValueError(f'Unknown depth mode: {mode}')
    # Start tracks at the current exposure to index the returned depths in its pixels.
    count, pixels, depths = flow_depth(current, previous, poses[::-1])
    info = {'candidates': count, 'tracks': len(pixels)}
    if mode == 'flow':
        sparse = np.full(current.shape[:2], np.nan, dtype=np.float32)
        sparse[pixels[:, 1], pixels[:, 0]] = depths
        return sparse, info
    depth, scale = fuse_depth(model.infer(current), pixels, depths)
    return depth, dict(info, scale=scale)


class FastDepth:
    """PINTO 146, RGB in [0,1]. Preserve raw output for a metric-scale check."""
    navigation_ready = False

    def __init__(self, checkpoint, threads=4):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        self.session = ort.InferenceSession(str(checkpoint), options, providers=['CPUExecutionProvider'])
        image, = self.session.get_inputs()
        if image.shape != [1, 3, 256, 320]:
            raise ValueError('Expected a static 256x320 FastDepth export')
        self.name = image.name

    def infer(self, rgb):
        import cv2
        image = cv2.resize(rgb, (320, 256))
        tensor = np.ascontiguousarray(image.transpose(2,0,1)[None], dtype=np.float32)/255.
        depth = self.session.run(None, {self.name: tensor})[0][0,0]
        return cv2.resize(depth, rgb.shape[:2][::-1])
