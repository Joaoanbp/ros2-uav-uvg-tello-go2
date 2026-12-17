#!/usr/bin/env python3
"""Capture fixed Gazebo views, replay RGB inference, and build a diagnostic report.

Capture uses test-harness pose commands, not autonomous navigation. Reference
depth is saved for evaluation only. Replay never feeds reference into inference.
"""

import argparse
import hashlib
from html import escape
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

import numpy as np

from perception_scenarios import ROOT, SAMPLE_POSES, SCENARIOS, make_world
from perception_eval import depth_metrics, depth_world_image
from depth_sources import flow_depth


def capture_scenario(scenario, output, short_pairs=False):
    poses_to_capture = SAMPLE_POSES
    if short_pairs:
        # Each previous exposure is 10 cm to the camera's right, with the same yaw.
        poses_to_capture = [pose for x, y, z, yaw in SAMPLE_POSES for pose in
                            ((x + .1*math.sin(yaw), y - .1*math.cos(yaw), z, yaw), (x, y, z, yaw))]
    os.environ['GZ_PARTITION'] = 'rgb-eval-' + uuid.uuid4().hex
    from depth_navigation import DepthObserver, synchronized_sample, rotation
    from gazebo_commands import CommandNode
    from mission import request
    from gz.msgs10.pose_pb2 import Pose

    output.mkdir(parents=True, exist_ok=True)
    world = make_world(scenario, output / 'world.sdf')
    samples = []
    with (output / 'gazebo.log').open('w') as log:
        server = subprocess.Popen(['gz', 'sim', '-s', '-r', '--headless-rendering', str(world)], stdout=log, stderr=subprocess.STDOUT)
        node = None
        try:
            node = CommandNode()
            # Evaluation-only observer: subscribe both streams; do not call observe/infer.
            observer = DepthObserver(node, recorder=True)
            deadline = time.monotonic() + 45
            while observer.count < 3:
                if time.monotonic() > deadline or server.poll() is not None:
                    raise RuntimeError(f'{scenario}: no camera stream; see {output / "gazebo.log"}')
                time.sleep(.05)
            for index, (x, y, z, yaw) in enumerate(poses_to_capture):
                pose = Pose(name='tello')
                pose.position.x, pose.position.y, pose.position.z = x, y, z
                pose.orientation.z, pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
                request(node, 'set_pose', pose)
                after = observer.count + 3
                deadline = time.monotonic() + 12
                matched = None
                while matched is None:
                    if time.monotonic() > deadline:
                        raise RuntimeError(f'{scenario}: no synchronized RGB/depth/pose')
                    with observer.lock:
                        frames, rgbs, poses = list(observer.frames), list(observer.rgb_references), list(observer.poses)
                        intrinsics = observer.intrinsics
                    for number, timestamp, _, reference in reversed(frames):
                        rgb = synchronized_sample(rgbs, timestamp)
                        own = synchronized_sample(poses, timestamp, .02)
                        if number < after or rgb is None or own is None or intrinsics is None:
                            continue
                        measured_yaw = math.atan2(rotation(own[2])[1, 0], rotation(own[2])[0, 0])
                        if math.dist(own[1], (x,y,z)) > .01 or abs(measured_yaw-yaw) > .01:
                            continue
                        matched = (timestamp, reference, rgb, own, intrinsics)
                        break
                    time.sleep(.02)
                timestamp, reference, rgb, own, intrinsics = matched
                filename = f'sample-{index:02d}.npz'
                np.savez_compressed(output / filename, rgb=rgb[1], reference=reference)
                samples.append({'file': filename, 'sim_time': timestamp, 'rgb_time': rgb[0],
                                'pose_time': own[0], 'pose_xyz': own[1], 'pose_xyzw': own[2],
                                'intrinsics': intrinsics, 'dimensions': list(reference.shape)})
                print(f'Captured {scenario} view {index+1}/{len(poses_to_capture)}', flush=True)
        finally:
            if node is not None:
                node.close()
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
    (output / 'manifest.json').write_text(json.dumps({
        'scenario': scenario, 'seed': 2026, 'mode': 'short_pairs' if short_pairs else 'stationary_test_fixture',
        'world_sha256': hashlib.sha256(world.read_bytes()).hexdigest(),
        'depth_convention': 'axial meters', 'samples': samples}, indent=2) + '\n')


def projection_checks(reference, sample, scenario):
    """Confirm Gazebo axial depth and extrinsics against fixture planes."""
    points = depth_world_image(reference, sample['intrinsics'], sample['pose_xyz'], sample['pose_xyzw'])
    valid = np.isfinite(reference) & (reference > .08) & (reference < 20)
    from depth_navigation import CAMERA_OFFSET, rotation
    origin = np.asarray(sample['pose_xyz']) + CAMERA_OFFSET @ rotation(sample['pose_xyzw']).T
    rays = depth_world_image(np.ones_like(reference), sample['intrinsics'], sample['pose_xyz'], sample['pose_xyzw']) - origin
    with np.errstate(divide='ignore', invalid='ignore'):
        ground_depth = -origin[2]/rays[..., 2]
    hits = origin + rays*ground_depth[..., None]
    v, _ = np.mgrid[:reference.shape[0], :reference.shape[1]]
    # Known visible fixture floor, selected analytically rather than by residual.
    floor = (valid & (v > reference.shape[0]*.8) & (ground_depth > 0) &
             (ground_depth < 20) & (hits[..., 0] < -.4) & (hits[..., 0] > -5.5) &
             (np.abs(hits[..., 1]) < 4.5))
    result = {'floor_pixels': int(floor.sum()),
              'floor_p95_height_error_m': float(np.percentile(np.abs(points[..., 2][floor]), 95)) if floor.any() else None}
    if scenario == 'wall':
        # The front face of the calibration wall is x=.5, y in [-1,1], z in [0,3].
        expected = (.5-origin[0])/rays[..., 0]
        hits = origin + rays*expected[..., None]
        mask = ((expected > .08) & (np.abs(hits[..., 1]) < .9) &
                (hits[..., 2] > .1) & (hits[..., 2] < 2.9) & valid)
        residual = np.abs(reference[mask]-expected[mask])
        result.update(wall_pixels=int(mask.sum()),
                      wall_p95_axial_error_m=float(np.percentile(residual, 95)) if residual.size else None)
    return result


def plot_sample(rgb, estimated, reference, path, title):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(rgb); axes[0].set_title('Front RGB')
    truth = np.isfinite(reference) & (reference > .08) & (reference < 20)
    for ax, data, label in ((axes[1], estimated, 'Estimated axial depth (m)'),
                            (axes[2], np.where(truth, reference, np.nan), 'Gazebo reference (m)')):
        im = ax.imshow(data, vmin=0, vmax=10, cmap='viridis')
        ax.set_title(label); fig.colorbar(im, ax=ax, fraction=.045)
    im = axes[3].imshow(np.where(truth, estimated-reference, np.nan), vmin=-3, vmax=3, cmap='coolwarm')
    axes[3].set_title('Estimate − reference (m)'); fig.colorbar(im, ax=axes[3], fraction=.045)
    for ax in axes:
        ax.axis('off')
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=115); plt.close(fig)


def evaluate(args):
    from depth_sources import MetricIndoorDepth, quality_from_rgb, validate_estimate
    from depth_navigation import SurfaceMap, project_depth
    model = MetricIndoorDepth(args.repository, args.checkpoint, args.device,
                              input_size=args.input_sizes[0], cpu_threads=4)
    result_dir = args.output / 'results'
    result_dir.mkdir(exist_ok=True)
    frames = []
    checkpoint_hash = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
    for size in args.input_sizes:
        model.input_size = size
        # Warmup is measured separately; no moving robot is involved in replay.
        warmup_start = time.monotonic()
        model.infer(np.full((480, 640, 3), 128, dtype=np.uint8))
        warmup = time.monotonic()-warmup_start
        for scenario in args.scenarios:
            directory = args.output / 'dataset' / scenario
            manifest = json.loads((directory / 'manifest.json').read_text())
            for index, sample in enumerate(manifest['samples']):
                with np.load(directory / sample['file']) as data:
                    rgb, reference = data['rgb'], data['reference']
                durations = []
                for _ in range(args.repeats):
                    began = time.monotonic(); estimated = model.infer(rgb)
                    durations.append(time.monotonic()-began)
                metrics = depth_metrics(estimated, reference, intrinsics=sample['intrinsics'],
                                        position=sample['pose_xyz'], quaternion=sample['pose_xyzw'])
                quality = quality_from_rgb(rgb)
                rejected = []
                try:
                    validate_estimate(estimated, reference.shape, max(durations))
                except RuntimeError as error:
                    rejected.append(str(error))
                if quality['luma_mean'] < 15 or quality['luma_mean'] > 240 or quality['saturated_fraction'] > .75 or quality['luma_std'] < 5:
                    rejected.append('Image quality gate')
                surface = SurfaceMap(sample['pose_xyz'][2])
                surface.integrate(project_depth(estimated, sample['intrinsics'], sample['pose_xyz'], sample['pose_xyzw']))
                if len(surface.voxels) > 400:
                    rejected.append('Surface-growth gate (>400 voxels)')
                png = f'{scenario}-{index:02d}-{size}.png'
                np.save(result_dir / f'{scenario}-{index:02d}-{size}.npy', estimated)
                plot_sample(rgb, estimated, reference, result_dir / png, f'{scenario}, view {index+1}, input {size}')
                row = {'scenario': scenario, 'view': index, 'input_size': size, 'panel': png,
                       'processing_seconds': durations, 'warmup_seconds': warmup,
                       'quality': quality, 'quality_gate_reasons': rejected,
                       'estimated_surface_voxels': len(surface.voxels), 'metrics': metrics,
                       'projection': projection_checks(reference, sample, scenario)}
                frames.append(row)
                print(f'{scenario} view {index+1} @{size}: MAE={metrics["mae_m"]:.2f}m, inference={max(durations):.2f}s, gates={len(rejected)}', flush=True)
    report = {'mode': 'stationary_evaluation_not_autonomous_flight', 'model': model.name,
              'rgb_navigation_approved': False,
              'checkpoint_sha256': checkpoint_hash, 'frames': frames,
              'device': args.device, 'cpu_threads': 4, 'repeats': args.repeats,
              'model_repository_commit': subprocess.check_output(
                  ['git', '-C', args.repository, 'rev-parse', 'HEAD'], text=True).strip(),
              'exploratory_limits': {'mae_m': .3, 'p95_error_m': .5, 'missed_near_fraction': .01, 'processing_s': .75},
              'localization': 'simulator truth; no camera-localization validation'}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    write_report(args.output, report)


def write_report(output, report):
    frames = report['frames']
    rows = []
    for scenario in dict.fromkeys(row['scenario'] for row in frames):
        for size in dict.fromkeys(row['input_size'] for row in frames):
            selected = [r for r in frames if r['scenario'] == scenario and r['input_size'] == size]
            if not selected:
                continue
            mae = np.mean([r['metrics']['mae_m'] for r in selected])
            p95 = max(r['metrics']['p95_absolute_error_m'] for r in selected)
            delay = np.percentile([t for r in selected for t in r['processing_seconds']], 95)
            missed = sum(r['metrics']['missed_near_pixels'] for r in selected)
            near = sum(r['metrics']['near_pixels_under_4m'] for r in selected)
            band_total = sum(r['metrics'].get('flight_band_pixels', 0) for r in selected)
            band_miss = sum(r['metrics'].get('flight_band_missed_pixels', 0) for r in selected)
            false_near = sum(r['metrics']['false_near_pixels'] for r in selected)
            far_pixels = sum(r['metrics'].get('far_pixels', 0) for r in selected)
            rate = missed/near if near else 0.
            gates = sum(bool(r['quality_gate_reasons']) for r in selected)
            band_rate = band_miss/band_total if band_total else None
            accuracy = mae <= .3 and p95 <= .5 and rate <= .01 and (band_rate is None or band_rate <= .01)
            passed = accuracy and delay <= .75 and gates == 0
            rows.append({'scenario': scenario, 'input_size': size, 'mean_frame_mae_m': float(mae),
                         'worst_frame_p95_m': float(p95), 'processing_p95_s': float(delay),
                         'missed_near_fraction': rate if near else None,
                         'false_near_fraction': false_near/far_pixels if far_pixels else None,
                         'flight_band_missed_fraction': band_rate,
                         'rejected_views': gates, 'views': len(selected),
                         'accuracy_pass': bool(accuracy), 'exploratory_pass': bool(passed)})
    report['summary'] = rows
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    def fmt(value, percent=False):
        return 'n/a' if value is None else (f'{100*value:.1f}%' if percent else f'{value:.2f}')
    table = []
    for r in rows:
        table.append('<tr>' + ''.join(f'<td>{v}</td>' for v in (
            escape(r['scenario']), r['input_size'], fmt(r['mean_frame_mae_m']), fmt(r['worst_frame_p95_m']),
            fmt(r['missed_near_fraction'], True), fmt(r['flight_band_missed_fraction'], True), fmt(r['false_near_fraction'], True),
            fmt(r['processing_p95_s']), f'{r["rejected_views"]}/{r["views"]}', 'PASS' if r['exploratory_pass'] else 'FAIL')) + '</tr>')
    panels = []
    for frame in frames:
        panels.append(f'<details><summary>{escape(frame["scenario"])} · view {frame["view"]+1} · input {frame["input_size"]}</summary>'
                      f'<img loading="lazy" src="results/{escape(frame["panel"])}" alt="RGB, estimated depth, Gazebo depth and error">'
                      f'<p>Gate reasons: {escape(", ".join(frame["quality_gate_reasons"]) or "none")}</p></details>')
    html = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Tello RGB depth evaluation</title><style>body{font:16px system-ui;max-width:1500px;margin:32px auto;padding:0 20px;background:#f5f7fb;color:#172033}table{border-collapse:collapse;width:100%;background:white}th,td{padding:10px;border-bottom:1px solid #ddd;text-align:left}img{width:100%}details{background:white;padding:12px;margin:10px 0}summary{cursor:pointer}p{max-width:1000px;line-height:1.5}</style>
<h1>Tello RGB depth evaluation</h1><p>Fixed test-fixture poses, simulator localization. Reference depth is used only for scoring. This is not an autonomous-flight acceptance report.</p>
<p>Exploratory limits: mean frame MAE ≤0.30 m, every frame p95 ≤0.50 m, missed pixels below 4 m ≤1%, inference p95 ≤0.75 s, and no image/map gate rejections. These limits are explicit experiment criteria, not a safety certification. Missing flight-band observations are shown as n/a.</p>
<p>RGB and Gazebo depth are paired within 5 ms; drone pose within 20 ms. The wall fixture independently checks axial depth and camera projection against a known plane. No reference-based rescaling or fitting is applied to model output.</p>
<table><thead><tr><th>Scenario</th><th>Input</th><th>MAE m</th><th>Worst p95 m</th><th>Overestimated near pixels</th><th>Missed near flight band</th><th>False near pixels</th><th>Infer p95 s</th><th>Rejected views</th><th>Criteria</th></tr></thead><tbody>'''
    wall_checks = [r['projection']['wall_p95_axial_error_m'] for r in frames
                   if r['scenario'] == 'wall' and r['projection'].get('wall_p95_axial_error_m') is not None]
    wall_text = f'<p>Worst wall-projection p95 residual: {1000*max(wall_checks):.1f} mm.</p>' if wall_checks else ''
    fov_text = ''
    if report.get('fov_diagnostic'):
        fov_text = '<h2>Field-of-view diagnostic</h2><p>The simulated camera has an 80° horizontal view. Hypersim training uses about 60°. These scores compare the same central pixels with full-image context versus a 60° RGB crop, without changing metric scale. Cropping leaves the image borders unobserved and is not enabled for navigation.</p><table><tr><th>Scenario</th><th>Full-context central MAE m</th><th>60° crop MAE m</th></tr>'
        for item in report['fov_diagnostic']:
            fov_text += f'<tr><td>{escape(item["scenario"])}</td><td>{item["full_context_metrics"]["mae_m"]:.2f}</td><td>{item["cropped_context_metrics"]["mae_m"]:.2f}</td></tr>'
        fov_text += '</table>'
    html += ''.join(table) + '</tbody></table>' + wall_text + fov_text + '<h2>Recorded views</h2>' + ''.join(panels) + '</html>'
    (output / 'report.html').write_text(html, encoding='utf-8')
    print(f'Report: {output / "report.html"}', flush=True)


def diagnose_fov(args):
    from depth_sources import MetricIndoorDepth
    report = json.loads((args.output / 'report.json').read_text())
    size = min(row['input_size'] for row in report['frames'])
    model = MetricIndoorDepth(args.repository, args.checkpoint, args.device, input_size=size)
    diagnostics = []
    for scenario in ('outdoor_clear', 'indoor_clear', 'wall', 'tree', 'poor_texture'):
        directory = args.output / 'dataset' / scenario
        if not (directory / 'manifest.json').exists():
            continue
        sample = json.loads((directory / 'manifest.json').read_text())['samples'][0]
        with np.load(directory / sample['file']) as data:
            rgb, reference = data['rgb'], data['reference']
        full = np.load(args.output / 'results' / f'{scenario}-00-{size}.npy')
        h, w = reference.shape
        # Training intrinsics from metric_depth/dataset/hypersim.py, not a fit to reference.
        crop_w = min(w, round(sample['intrinsics'][0] / (886.81/1024)))
        crop_h = min(h, round(crop_w*h/w))
        x, y = (w-crop_w)//2, (h-crop_h)//2
        selection = np.s_[y:y+crop_h, x:x+crop_w]
        estimated = model.infer(rgb[selection])
        diagnostic = {'scenario': scenario, 'input_size': size, 'crop_xywh': [x, y, crop_w, crop_h],
                      'full_context_metrics': depth_metrics(full[selection], reference[selection]),
                      'cropped_context_metrics': depth_metrics(estimated, reference[selection])}
        diagnostics.append(diagnostic)
        print(f'FOV {scenario}: full={diagnostic["full_context_metrics"]["mae_m"]:.2f}m, crop={diagnostic["cropped_context_metrics"]["mae_m"]:.2f}m', flush=True)
    report['fov_diagnostic'] = diagnostics
    refresh_report(args, report)


def refresh_report(args, report=None):
    from depth_sources import quality_from_rgb
    if report is None:
        report = json.loads((args.output / 'report.json').read_text())
    for row in report['frames']:
        directory = args.output / 'dataset' / row['scenario']
        sample = json.loads((directory / 'manifest.json').read_text())['samples'][row['view']]
        with np.load(directory / sample['file']) as data:
            row['quality'] = quality_from_rgb(data['rgb'])
            estimated = np.load(args.output / 'results' / f'{row["scenario"]}-{row["view"]:02d}-{row["input_size"]}.npy')
            row['metrics'] = depth_metrics(estimated, data['reference'], intrinsics=sample['intrinsics'],
                                           position=sample['pose_xyz'], quaternion=sample['pose_xyzw'])
            row['projection'] = projection_checks(data['reference'], sample, row['scenario'])
    report['rgb_navigation_approved'] = False
    write_report(args.output, report)


def evaluate_flow(args):
    for scenario in args.scenarios:
        folder = args.output / 'dataset' / scenario
        samples = json.loads((folder / 'manifest.json').read_text())['samples']
        errors = []
        total = accepted = 0
        for a, b in zip(samples, samples[1:]):
            with np.load(folder / a['file']) as first, np.load(folder / b['file']) as second:
                count, pixels, depths = flow_depth(first['rgb'], second['rgb'], (a, b))
                total += count
                accepted += len(depths)
                ref = first['reference'][pixels[:, 1], pixels[:, 0]]
                valid = (ref > .08) & (ref < 20)
                errors.extend(abs(depths[valid] - ref[valid]))
        print(scenario, 'corners', total, 'accepted', accepted, 'scored', len(errors),
              'MAE_m', round(float(np.mean(errors)), 3) if errors else None)


def comparison_metrics(estimate, reference, band, shared):
    """Accumulate errors only on valid pixels and misses over the whole flight band."""
    truth = np.isfinite(reference) & (reference > .08) & (reference < 20)
    valid = truth & np.isfinite(estimate) & (estimate > .08) & (estimate < 20)
    common = valid & shared
    error = estimate[valid].astype(float) - reference[valid]
    band = band & truth & (reference < 4)
    missed = band & (~valid | (estimate > reference + .5))
    return dict(truth=int(truth.sum()), valid=int(valid.sum()), shared=int(common.sum()),
                band=int(band.sum()), missed=int(missed.sum()),
                abs_m=float(np.abs(error).sum()), sq_m2=float(error @ error),
                abs_rel=float((abs(error) / reference[valid]).sum()),
                shared_abs_m=float(np.abs(estimate[common] - reference[common]).sum()))


def comparison_summary(rows):
    def total(key):
        return sum(row['counts'][key] for row in rows)

    def mean(key, denominator):
        return total(key) / total(denominator) if total(denominator) else None

    times = [ms for row in rows for ms in row['processing_ms']]
    mse = mean('sq_m2', 'valid')
    return dict(frames=len(rows), valid_pixels=total('valid'), shared_pixels=total('shared'),
                coverage=mean('valid', 'truth'), mae_m=mean('abs_m', 'valid'),
                rmse_m=math.sqrt(mse) if mse is not None else None,
                abs_rel=mean('abs_rel', 'valid'), shared_mae_m=mean('shared_abs_m', 'shared'),
                band_pixels=total('band'), missed_band_fraction=mean('missed', 'band'),
                p50_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)),
                throughput_fps=1000 / float(np.mean(times)))


def compare_pairs(args):
    """Independent, warmed end-to-end CPU processing of the same ordered pairs."""
    import cv2
    import onnxruntime as ort
    from depth_sources import Yolo26Depth, pair_depth

    cv2.setNumThreads(1)
    model = Yolo26Depth(args.yolo_depth)
    modes = ('yolo26', 'flow', 'fusion')
    rows = []
    results = args.output / 'estimates'
    results.mkdir(exist_ok=True)
    for scenario in args.scenarios:
        folder = args.output / 'pairs' / scenario
        manifest = json.loads((folder / 'manifest.json').read_text())
        samples = manifest['samples']
        if manifest['mode'] != 'short_pairs' or not samples or len(samples) % 2:
            raise ValueError(f'{scenario}: expected previous/current pairs')
        for i in range(0, len(samples), 2):
            prev, cur = samples[i:i+2]
            with np.load(folder / prev['file']) as a, np.load(folder / cur['file']) as b:
                previous, current, reference = a['rgb'], b['rgb'], b['reference']
            poses = (prev, cur)
            if not rows:
                for mode in modes:
                    pair_depth(mode, previous, current, poses, model)
            predictions, info = {}, {}
            timings = {mode: [] for mode in modes}
            for repetition in range(args.repeats):
                offset = (i//2 + repetition) % len(modes)
                for mode in modes[offset:] + modes[:offset]:
                    start = time.perf_counter()
                    predictions[mode], info[mode] = pair_depth(mode, previous, current, poses, model)
                    timings[mode].append((time.perf_counter() - start) * 1000)
            np.savez_compressed(results / f'{scenario}-{i//2}.npz', **predictions)
            world = depth_world_image(reference, cur['intrinsics'], cur['pose_xyz'], cur['pose_xyzw'])
            band = abs(world[..., 2] - cur['pose_xyz'][2]) <= .375
            shared = np.logical_and.reduce([(depth > .08) & (depth < 20) for depth in predictions.values()])
            for mode, depth in predictions.items():
                counts = comparison_metrics(depth, reference, band, shared)
                rows.append(dict(mode=mode, scenario=scenario, pair=i//2, counts=counts,
                                 processing_ms=timings[mode], **info[mode]))
        print(f'Evaluated {scenario}', flush=True)
    summary = {mode: comparison_summary([r for r in rows if r['mode'] == mode]) for mode in modes}
    report = dict(summary=summary, fusion_fallbacks=sum(r['mode'] == 'fusion' and r['scale'] is None for r in rows),
                  checkpoint_sha256=hashlib.sha256(args.yolo_depth.read_bytes()).hexdigest(),
                  opencv=cv2.__version__, numpy=np.__version__, onnxruntime=ort.__version__,
                  onnx_cpu_threads=4, repeats=args.repeats, navigation_ready=False, frames=rows)
    (args.output / 'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    write_comparison(args.output, report)
    print(json.dumps(summary, indent=2))


def write_comparison(output, report):
    """Standalone report, including sparse support and the actual reference images."""
    import base64
    import cv2

    names = {'yolo26': 'YOLO26n Depth', 'flow': 'Fluxo óptico', 'fusion': 'Fusão'}
    columns = [('mae_m', 'MAE (m)'), ('rmse_m', 'RMSE (m)'), ('shared_mae_m', 'MAE comum (m)'),
               ('coverage', 'Cobertura'), ('missed_band_fraction', 'Falhas na faixa'),
               ('p50_ms', 'P50 (ms)'), ('p95_ms', 'P95 (ms)'), ('throughput_fps', 'Quadros/s')]

    def table(summary):
        rows = ['<table><tr><th>Método</th>' + ''.join(f'<th>{title}</th>' for _, title in columns) + '</tr>']
        for mode, item in summary.items():
            cells = []
            for key, _ in columns:
                value = item[key]
                fmt = '.3%' if key in ('coverage', 'missed_band_fraction') else '.3f'
                cells.append('<td>' + ('—' if value is None else format(value, fmt)) + '</td>')
            rows.append(f'<tr><th>{names[mode]}</th>{"".join(cells)}</tr>')
        return '<div class="scroll">' + ''.join(rows) + '</table></div>'

    def panel(title, image):
        data = base64.b64encode(cv2.imencode('.png', image)[1]).decode()
        return f'<figure><figcaption>{title}</figcaption><img alt="{title}" src="data:image/png;base64,{data}"></figure>'

    def color(depth, sparse=False):
        valid = np.isfinite(depth) & (depth > .08) & (depth < 20)
        values = np.where(valid, depth, 0)
        if sparse:
            values = cv2.dilate(values, np.ones((7, 7), np.uint8))
        image = cv2.applyColorMap(np.clip(values * 25.5, 0, 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        image[values == 0] = 0
        return image

    summary = report['summary']
    parts = ['''<!doctype html><html lang="pt-BR"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tello EDU · Profundidade</title>
<style>
body{font:16px/1.5 system-ui;color:#183244;max-width:1320px;margin:auto;padding:3vw}
h1,h2{line-height:1.2}p{max-width:85ch}.scroll{overflow:auto}table{width:100%;border-collapse:collapse}
th,td{padding:.7em;border-bottom:1px solid #c8d6db;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
th:first-child{text-align:left}tr:first-child{background:#163d4d;color:white}
summary{cursor:pointer;font-weight:650;color:#05635e;padding:1em 0}
section{margin:2em 0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:8px}
figure{margin:0}img{width:100%}figcaption{font-size:14px}
</style><body><h1>Tello EDU · Profundidade no Gazebo</h1>''',
             f'<p>{summary["fusion"]["frames"]} pares de bancada com translação de 10 cm e pose simulada. '
             f'A fusão manteve a previsão original em {report["fusion_fallbacks"]} pares. '
             'Tempos de CPU após aquecimento, sem transmissão, comando ou frenagem.</p>', table(summary),
             '<p>O MAE comum usa os mesmos pixels nos três métodos. Cobertura é a fração de pixels de referência '
             'com medida válida. Falha é uma medida ausente ou superestimada em mais de 0,5 m em um pixel a menos '
             'de 4 m e até 37,5 cm acima ou abaixo do drone. Traço indica ausência de amostras.</p>'
             '<p>Escala das imagens de profundidade em metros. Roxo indica proximidade e amarelo indica 10 m ou mais. '
             'Preto indica ausência de medida válida. Pontos do fluxo ampliados apenas para visualização.</p>']
    for scenario in dict.fromkeys(row['scenario'] for row in report['frames']):
        rows = [r for r in report['frames'] if r['scenario'] == scenario]
        folder = output / 'pairs' / scenario
        samples = json.loads((folder / 'manifest.json').read_text())['samples']
        parts.extend([f'<section><h2>{escape(scenario)}</h2>',
                      table({m: comparison_summary([r for r in rows if r['mode'] == m]) for m in names})])
        for row in (r for r in rows if r['mode'] == 'fusion'):
            i = row['pair']
            scale = 'sem ajuste' if row['scale'] is None else f'escala ×{row["scale"]:.3f}'
            parts.append(f'<details><summary>Par {i+1} · {row["tracks"]} pontos · {scale}</summary><div class="grid">')
            with np.load(folder / samples[2*i+1]['file']) as sample, np.load(output / 'estimates' / f'{scenario}-{i}.npz') as maps:
                parts.extend([panel('RGB', sample['rgb'][..., ::-1]), panel('Gazebo', color(sample['reference']))])
                parts.extend(panel(title, color(maps[m], m == 'flow')) for m, title in names.items())
            parts.append('</div></details>')
        parts.append('</section>')
    (output / 'comparison.html').write_text(''.join(parts) + '</body></html>', encoding='utf-8')


def compare_fast(args):
    """Use the exact pairs and support from an existing comparison, without overwriting it."""
    import cv2
    from depth_sources import FastDepth
    cv2.setNumThreads(1)
    model = FastDepth(args.fast_depth)
    rows = []
    for scenario in args.scenarios:
        folder = args.output / 'pairs' / scenario
        samples = json.loads((folder / 'manifest.json').read_text())['samples']
        for i, cur in enumerate(samples[1::2]):
            with np.load(folder / cur['file']) as b:
                rgb, reference = b['rgb'], b['reference']
            if not rows:
                model.infer(rgb)
            durations = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                pred = model.infer(rgb)
                durations.append((time.perf_counter()-start)*1000)
            world = depth_world_image(reference, cur['intrinsics'], cur['pose_xyz'], cur['pose_xyzw'])
            band = abs(world[..., 2] - cur['pose_xyz'][2]) <= .375
            with np.load(args.output / 'estimates' / f'{scenario}-{i}.npz') as data:
                masks = [data[key] for key in ('flow','fusion','yolo26')]
                shared = np.logical_and.reduce([(a > .08) & (a < 20) for a in masks])
            counts = comparison_metrics(pred, reference, band, shared)
            rows.append(dict(scenario=scenario, pair=i, counts=counts, processing_ms=durations))
    report = dict(summary=comparison_summary(rows), frames=rows, navigation_ready=False,
                  checkpoint_sha256=hashlib.sha256(args.fast_depth.read_bytes()).hexdigest())
    (args.output / 'fastdepth.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report['summary'], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--fast-depth', type=Path, help='Benchmark a FastDepth ONNX on the saved pairs')
    parser.add_argument('--compare', action='store_true', help='Compare YOLO26n, flow and fusion on 10 cm pairs')
    parser.add_argument('--yolo-depth', type=Path, default=ROOT / 'models/yolo26n-depth.onnx')
    parser.add_argument('--scenarios', nargs='+', choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument('--short-pairs', action='store_true', help='Capture independent 10 cm pairs for comparison')
    parser.add_argument('--flow', action='store_true', help='Evaluate sparse optical flow on saved pairs')
    parser.add_argument('--capture', action='store_true', help='Recapture dataset before evaluation')
    parser.add_argument('--capture-only', action='store_true')
    parser.add_argument('--capture-scenario', choices=SCENARIOS, help=argparse.SUPPRESS)
    parser.add_argument('--input-sizes', type=int, nargs='+', default=[252, 518])
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--repository', default=str(ROOT / 'third_party/Depth-Anything-V2'))
    parser.add_argument('--checkpoint', default=str(ROOT / 'models/depth_anything_v2_metric_hypersim_vits.pth'))
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--diagnose-fov', action='store_true', help='Add a camera-FOV diagnostic to an existing report')
    parser.add_argument('--refresh-report', action='store_true', help='Recompute metrics from saved estimates without inference')
    args = parser.parse_args()
    if args.output is None:
        args.output = ROOT / 'artifacts' / ('depth-comparison' if args.compare or args.short_pairs or args.fast_depth else 'perception-evaluation')
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.repeats < 1 or min(args.input_sizes) < 98:
        parser.error('repeats must be positive and input sizes >=98')
    if args.fast_depth:
        compare_fast(args)
        return
    if args.compare:
        if any((args.capture, args.capture_only, args.flow, args.refresh_report, args.diagnose_fov, args.short_pairs)):
            parser.error('--compare replays saved pairs. Capture first with --capture-only --short-pairs')
        compare_pairs(args)
        return
    if args.short_pairs and not (args.capture_only or args.capture_scenario):
        parser.error('--short-pairs requires --capture-only')
    if args.capture_scenario:
        dataset = 'pairs' if args.short_pairs else 'dataset'
        capture_scenario(args.capture_scenario, args.output / dataset / args.capture_scenario, args.short_pairs)
        return
    if args.diagnose_fov:
        diagnose_fov(args)
        return
    if args.refresh_report:
        refresh_report(args)
        return
    if args.capture or args.capture_only:
        for scenario in args.scenarios:
            subprocess.run([sys.executable, __file__, '--capture-scenario', scenario, '--output', str(args.output),
                            *(['--short-pairs'] if args.short_pairs else [])], check=True)
    if not args.capture_only:
        if args.flow:
            evaluate_flow(args)
        else:
            evaluate(args)


if __name__ == '__main__':
    main()
