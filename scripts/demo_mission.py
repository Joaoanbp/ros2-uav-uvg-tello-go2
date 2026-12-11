#!/usr/bin/env python3
"""Kinematic Tello/Go2 demonstrations in the uav_ugv world."""

import argparse
import math
import time

WORLD = "uav_ugv"
POSE_SERVICE = f"/world/{WORLD}/set_pose/blocking"
CONTROL_SERVICE = f"/world/{WORLD}/control"


def request(node, service, message, request_type):
    from gz.msgs10.boolean_pb2 import Boolean

    executed, response = node.request(
        service, message, request_type, Boolean, 2000
    )
    if not executed or not response.data:
        raise RuntimeError(f"Gazebo service request failed: {service}")


def set_paused(node, paused):
    from gz.msgs10.world_control_pb2 import WorldControl

    request(node, CONTROL_SERVICE, WorldControl(pause=paused), WorldControl)


def set_pose(node, name, x, y, z, qz=0.0, qw=1.0):
    from gz.msgs10.pose_pb2 import Pose

    pose = Pose(name=name)
    pose.position.x = x
    pose.position.y = y
    pose.position.z = z
    pose.orientation.z = qz
    pose.orientation.w = qw
    request(node, POSE_SERVICE, pose, Pose)


def smoothstep(value):
    return value * value * (3.0 - 2.0 * value)


def run_combined():
    from gz.transport13 import Node

    node = Node()

    # Direct pose commands are intentionally run while physics is paused. This
    # prevents gravity and ArduPilot from fighting the kinematic smoke test.
    set_paused(node, True)
    set_pose(node, "tello", 0.0, 0.0, 0.09)
    set_pose(node, "go2_edu", 1.5, 0.0, 0.46, 1.0, 0.0)

    print("Tello: ascending to 5 meters...", flush=True)
    for step in range(1, 101):
        fraction = smoothstep(step / 100.0)
        altitude = 0.09 + (5.0 - 0.09) * fraction
        set_pose(node, "tello", 0.0, 0.0, altitude)
        time.sleep(0.05)

    print("Go2 EDU: moving forward 2 meters...", flush=True)
    for step in range(1, 81):
        fraction = smoothstep(step / 80.0)
        # Go2 starts at yaw=pi, so forward is negative world X.
        x_position = 1.5 - 2.0 * fraction
        set_pose(node, "go2_edu", x_position, 0.0, 0.46, 1.0, 0.0)
        time.sleep(0.05)

    set_pose(node, "tello", 0.0, 0.0, 5.0)
    set_pose(node, "go2_edu", -0.5, 0.0, 0.46, 1.0, 0.0)
    print("Mission complete: Tello altitude=5 m, Go2 displacement=2 m.")
    print("Gazebo remains paused. Press Play to resume physics.")


def positive_distance(value):
    distance = float(value)
    if not math.isfinite(distance) or distance <= 0:
        raise argparse.ArgumentTypeError("distance must be a positive finite number")
    return distance


def run_go2(distance):
    from gz.transport13 import Node

    node = Node()
    for attempt in range(5):
        try:
            set_paused(node, True)
            break
        except RuntimeError:
            if attempt == 4:
                raise
            time.sleep(1)

    # The model faces negative world X (yaw=pi).
    set_pose(node, "go2_edu", 1.5, 0.0, 0.46, 1.0, 0.0)
    print(f"Go2: moving forward {distance:g} m", flush=True)
    time.sleep(1)
    steps = max(1, math.ceil(distance * 60))
    start = time.monotonic()
    for step in range(1, steps + 1):
        x = 1.5 - distance * smoothstep(step / steps)
        set_pose(node, "go2_edu", x, 0.0, 0.46, 1.0, 0.0)
        time.sleep(max(0, start + step * 0.05 - time.monotonic()))
    print(f"Go2: finished at X={1.5 - distance:g} m; Gazebo remains paused.",
          flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('combined', help='Raise Tello to 5 m, then move Go2 2 m')
    go2 = commands.add_parser('go2', help='Move Go2 forward with physics paused')
    go2.add_argument('--distance', type=positive_distance, default=5.0,
                     help='Distance in meters (default: 5)')
    args = parser.parse_args(argv)
    if args.command == 'combined':
        run_combined()
    else:
        run_go2(args.distance)


if __name__ == '__main__':
    main()
