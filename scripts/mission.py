#!/usr/bin/env python3
"""Plan, preview, export and fly rectangular or polygonal Tello missions."""

import argparse
from dataclasses import asdict
from html import escape
import json
import math
from pathlib import Path
import threading
import time

from coverage_plan import (add_coverage_arguments, add_navigation_arguments,
                           coverage_lanes, finite_coordinate, rectangular_waypoints)
from roi_plan import add_roi_arguments, apply_drawn_mission, gps_origin, gps_point, plan_from_args, plan_summary


WORLD = "tello_only"


def request(node, service, message):
    from gz.msgs10.boolean_pb2 import Boolean

    executed, response = node.request(
        # The first camera render can stall an update while shaders are loaded.
        f"/world/{WORLD}/{service}", message, type(message), Boolean, 10000
    )
    if not executed or not response.data:
        reason = "timeout" if not executed else "request rejected"
        raise RuntimeError(f"Gazebo request failed: {service} ({reason})")


def move(node, start, end, yaw, speed=1.5, target_yaw=None):
    from gz.msgs10.pose_pb2 import Pose

    dx, dy = end[0] - start[0], end[1] - start[1]
    if target_yaw is None:
        target_yaw = math.atan2(dy, dx) if math.hypot(dx, dy) > 0.001 else yaw
    turn = math.atan2(math.sin(target_yaw - yaw), math.cos(target_yaw - yaw))
    duration = max(math.dist(start, end) / speed, abs(turn), 0.1)
    steps = math.ceil(duration * 20)
    began = time.monotonic()
    for step in range(1, steps + 1):
        fraction = step / steps
        blend = fraction * fraction * (3 - 2 * fraction)
        pose = Pose(name="tello")
        pose.position.x, pose.position.y, pose.position.z = (
            a + (b - a) * blend for a, b in zip(start, end)
        )
        angle = yaw + turn * blend
        pose.orientation.z = math.sin(angle / 2)
        pose.orientation.w = math.cos(angle / 2)
        # Queue the pose; the image/pose observer confirms application from fresh
        # timestamped sensor data before the navigator permits another step.
        request(node, "set_pose", pose)
        time.sleep(max(0, began + duration * fraction - time.monotonic()))
    return target_yaw


def save_gps(path, start, target=None):
    # Project the first confirmed candidate onto the flat ground.
    victim = gps_point(*target['position_xyz'][:2]) if target is not None else None
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps({'inicio_voo': start, 'vitima': victim},
                                    indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def takeoff_fix(node, position):
    from gz.msgs10.navsat_pb2 import NavSat
    from depth_navigation import message_prototypes

    expected = gps_point(*position)
    ground = gps_origin()[2]
    ready = threading.Event()
    start = {}

    def receive(fix):
        # Ignore samples from the spawn position queued before set_pose.
        if (not ready.is_set() and abs(fix.latitude_deg - expected['latitude']) < 1e-7
                and abs(fix.longitude_deg - expected['longitude']) < 1e-7
                and abs(fix.altitude - ground - position[2]) < .01):
            start.update(latitude=round(fix.latitude_deg, 9), longitude=round(fix.longitude_deg, 9),
                         altura_m=round(fix.altitude - ground, 3))
            ready.set()

    prototypes = message_prototypes(NavSat)
    node.subscribe(NavSat, '/tello/gps', receive)
    try:
        if not ready.wait(15):
            raise RuntimeError('Sem leitura GPS na base de partida')
        return start
    finally:
        node.unsubscribe('/tello/gps')


def fly_waypoints(home, waypoints, altitude=1.6, *, depth_source=None, evaluation_dir=None,
                  coverage_plan=None, coverage_mode='fixed', gps_json=None, person_model=None):
    """Kinematic flight with image-driven avoidance during horizontal motion."""
    from gz.msgs10.pose_pb2 import Pose
    from gz.msgs10.world_control_pb2 import WorldControl
    from gazebo_commands import CommandNode
    from depth_navigation import Navigator
    from perception_eval import EvaluationRecorder

    if person_model:
        from target_perception import PersonDetector
        if not getattr(depth_source, 'geometry_mode', False):
            raise ValueError('Detecção de pessoas requer a missão RGB com --depth-source yolo')
        detector = PersonDetector(person_model)
    node = CommandNode()
    extent = [home, *[p[:2] for _, p in waypoints]]
    bounds = (min(p[0] for p in extent)-2, max(p[0] for p in extent)+2,
              min(p[1] for p in extent)-2, max(p[1] for p in extent)+2)
    recorder = EvaluationRecorder(evaluation_dir) if evaluation_dir else None
    navigator = Navigator(node, altitude, bounds, depth_source=depth_source, recorder=recorder)
    if person_model:
        navigator.target_tracker.detector = detector
    if coverage_plan is not None:
        navigator.set_target_roi(coverage_plan.polygon)
    adaptive = coverage_mode == 'adaptive' and coverage_plan is not None
    if adaptive:
        navigator.enable_coverage(coverage_plan)
    # tello_only makes the drone static for direct-pose flight. Keep simulation
    # time advancing so RGB sensors publish new frames throughout the mission.
    request(node, "control", WorldControl(pause=False))
    position, yaw = (*home, 0.09), 0.0
    pose = Pose(name="tello")
    pose.position.x, pose.position.y, pose.position.z = position
    pose.orientation.w = 1.0
    request(node, "set_pose", pose)
    print(f"Starting position: {position}", flush=True)
    time.sleep(0.5)
    try:
        if gps_json is not None:
            save_gps(gps_json, None)
            start = takeoff_fix(node, position)
            save_gps(gps_json, start)
            navigator.on_target = lambda target: save_gps(gps_json, start, target)
        print(f'Takeoff: {(*home, altitude)}', flush=True)
        yaw = move(node, position, (*home, altitude), yaw)
        position = (*home, altitude)
        initial = waypoints
        if adaptive:
            perimeter_count = sum(leg.kind == 'perimeter' for leg in coverage_plan.legs)
            initial = waypoints[:perimeter_count+1]
        for label, target in initial:
            print(f"{label}: {target}", flush=True)
            position, yaw = navigator.go(position, target, yaw)
        if adaptive:
            position, yaw = navigator.cover(position, yaw)
        print(f'Return home: {(*home, altitude)}', flush=True)
        position, yaw = navigator.go(position, (*home, altitude), yaw, adaptive=adaptive)
        if math.dist(position, (*home, altitude)) > .05:
            raise RuntimeError('Base inacessível; mantendo altitude, sem pouso automático')
        yaw = move(node, position, (*home, .09), yaw)
        navigator.state = f'Missão concluída · {navigator.skipped} waypoints inacessíveis'
        navigator.route = []
        navigator.publish()
    except (RuntimeError, KeyboardInterrupt) as error:
        navigator.state = f'PARADO: {error}'
        navigator.route = []
        navigator.publish()
        raise
    finally:
        if recorder is not None:
            recorder.close()
        node.close()
    print("Search complete. Tello landed; simulation remains running for the cameras.", flush=True)


def make_depth_source(args):
    if args.depth_source == 'yolo':
        from yolo_geometry import YoloKnownPillar
        return YoloKnownPillar(args.yolo_checkpoint, args.yolo_profile, device=args.depth_device)
    from depth_sources import GazeboDepth, MetricIndoorDepth
    if args.depth_source == 'gazebo':
        return GazeboDepth()
    if args.depth_input_size < 98 or args.depth_cpu_threads < 1:
        raise ValueError('depth-input-size deve ser >= 98 e depth-cpu-threads >= 1')
    return MetricIndoorDepth(args.depth_repository, args.depth_checkpoint, args.depth_device,
                             args.depth_input_size, args.depth_cpu_threads)


def mission_waypoints(plan, altitude=1.6):
    return [('ROI entry', (*plan.legs[0].start, altitude)),
            *((f'{leg.kind} {index + 1}/{len(plan.legs)}', (*leg.end, altitude))
              for index, leg in enumerate(plan.legs))]


def save_preview(path, plan, shape, home):
    """Standalone SVG preview, requiring only the Python standard library."""
    points = [*plan.polygon, home]
    xmin, xmax = min(p[0] for p in points), max(p[0] for p in points)
    ymin, ymax = min(p[1] for p in points), max(p[1] for p in points)
    scale = min(780 / (xmax - xmin), 620 / (ymax - ymin))

    def xy(point):
        return (60 + (point[0] - xmin) * scale, 710 - (point[1] - ymin) * scale)

    def line(a, b, color, width=1.6, dashed=False):
        x1, y1 = xy(a)
        x2, y2 = xy(b)
        dash = ' stroke-dasharray="6 5"' if dashed else ''
        return (f'<line x1="{x1:.3f}" y1="{y1:.3f}" x2="{x2:.3f}" y2="{y2:.3f}" '
                f'stroke="{color}" stroke-width="{width}"{dash}/>')

    coordinates = ' '.join(f'{x:.3f},{y:.3f}' for x, y in map(xy, plan.polygon))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="800" viewBox="0 0 900 800">',
           '<rect width="900" height="800" fill="#f8fafc"/>',
           '<g font-family="sans-serif" fill="#172033">',
           f'<text x="30" y="32" font-size="23">Zigzag {escape(shape)} — plano da missão</text>',
           f'<text x="30" y="58" font-size="13">{escape(plan_summary(plan))}</text>',
           f'<polygon points="{coordinates}" fill="#e2f4e8" stroke="#15803d" stroke-width="3"/>']
    for leg in plan.legs:
        if leg.kind != 'perimeter':
            svg.append(line(leg.start, leg.end, '#2563eb' if leg.kind == 'sweep' else '#d97706',
                            dashed=leg.kind == 'transit'))
    svg.extend((line(home, plan.legs[0].start, '#64748b', dashed=True),
                line(plan.legs[-1].end, home, '#64748b', dashed=True)))
    hx, hy = xy(home)
    svg.append(f'<circle cx="{hx:.3f}" cy="{hy:.3f}" r="5" fill="#172033"/>')
    svg.append(f'<text x="{hx + 8:.3f}" y="{hy - 8:.3f}" font-size="14">Base</text>')
    sx, sy = xy(plan.legs[0].start)
    svg.append(f'<circle cx="{sx:.3f}" cy="{sy:.3f}" r="5" fill="#15803d"/>')
    legend = ('Verde: perímetro voado primeiro · Azul: zigzag · Laranja: conexões'
              if any(leg.kind == 'perimeter' for leg in plan.legs)
              else 'Verde: limite da região · Azul: zigzag · Laranja: conexões')
    svg.extend([f'<text x="30" y="750" font-size="14">{legend}</text>',
                '<text x="30" y="775" font-size="13">Cinza: ida/retorno à base · X → / Y ↑ · Plano ideal, não trajetória medida</text>',
                '</g></svg>'])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(svg), encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description='Zigzag: perímetro e cobertura no mundo tello_only.')
    add_roi_arguments(parser, include_shape=True)
    parser.add_argument('--gps-json', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'artifacts/missao-gps.json',
                        help='Salva partida e possível vítima durante o voo')
    add_coverage_arguments(parser)
    add_navigation_arguments(parser)
    parser.add_argument('--start-x', type=finite_coordinate, default=-7.0)
    parser.add_argument('--start-y', type=finite_coordinate, default=-5.0)
    parser.add_argument('--dry-run', action='store_true', help='Planeja sem executar no Gazebo')
    parser.add_argument('--preview', type=Path, help='Salva prévia SVG e não executa no Gazebo')
    parser.add_argument('--plan-json', type=Path, help='Exporta geometria, trechos e waypoints em JSON')
    args = parser.parse_args(argv)
    shape = args.shape
    try:
        if shape == 'drawn':
            apply_drawn_mission(args)
        if shape == 'rectangle':
            from adaptive_coverage import rectangular_plan
            lanes = coverage_lanes(args.footprint_width, args.side_overlap)
            home = (args.start_x, args.start_y)
            plan = rectangular_plan(lanes, home, args.altitude,
                                    args.footprint_width, args.side_overlap)
            waypoints = rectangular_waypoints(lanes, home, args.altitude)
        else:
            plan = plan_from_args(args, shape)
            waypoints = mission_waypoints(plan, args.altitude)
    except ValueError as error:
        parser.error(str(error))
    home = (args.start_x, args.start_y)
    print(f'Zigzag {shape} — {plan_summary(plan)}', flush=True)
    if args.coverage_mode == 'adaptive':
        print('Faixas são guias nominais; execução cobre solo observado e pode avançar para outra faixa.', flush=True)
    if shape == 'random':
        print(f'Semente: {args.seed}', flush=True)
    if args.plan_json:
        args.plan_json.parent.mkdir(parents=True, exist_ok=True)
        args.plan_json.write_text(json.dumps({
            'shape': shape, 'seed': args.seed if shape == 'random' else None,
            'home': home, 'altitude': args.altitude,
            'footprint_model': 'ideal circular footprint; diameter in meters',
            'coverage_mode': args.coverage_mode,
            **asdict(plan), 'waypoints': waypoints,
        }, indent=2) + '\n', encoding='utf-8')
    if args.preview:
        save_preview(args.preview, plan, shape, home)
        print(f'Prévia: {args.preview}', flush=True)
    if args.dry_run or args.preview:
        print('Somente planejamento; nenhuma missão executada.', flush=True)
        return
    source = make_depth_source(args)
    fly_waypoints(home, waypoints, args.altitude,
                  depth_source=source, evaluation_dir=args.evaluation_dir,
                  coverage_plan=plan, coverage_mode=args.coverage_mode, gps_json=args.gps_json, person_model=args.person_model)


if __name__ == '__main__':
    main()
