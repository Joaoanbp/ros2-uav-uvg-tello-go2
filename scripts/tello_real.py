#!/usr/bin/env python3
"""Physical Tello EDU connection, ground video/YOLO test, and bounded hover test.

Runs on the computer connected to the drone's Wi-Fi. Never loads Gazebo or
executes the simulated mission. Only the explicit 'hover' command takes off.
"""

import argparse
import json
import math
from pathlib import Path
import sys
import threading
import time


class LatestVideo:
    """Decode continuously, keeping one frame regardless of inference speed."""

    def __init__(self, port=11111):
        self.port = port
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.sample = None
        self.error = None
        self.worker = threading.Thread(target=self.decode, daemon=True)

    def publish(self, frame):
        with self.lock:
            number = 1 if self.sample is None else self.sample[0] + 1
            self.sample = (number, time.monotonic(), frame)

    def latest(self):
        with self.lock:
            return self.sample

    def decode(self):
        try:
            import av

            address = f'udp://0.0.0.0:{self.port}?overrun_nonfatal=1&fifo_size=1024'
            with av.open(address, format='h264', timeout=(5., 2.), options={
                'fflags': 'nobuffer', 'flags': 'low_delay',
                'probesize': '32768', 'analyzeduration': '0',
            }) as container:
                # Frame threading adds decoder delay. Decode all compressed
                # frames to preserve H.264 references; discard only decoded ones.
                container.streams.video[0].codec_context.thread_count = 1
                for frame in container.decode(video=0):
                    if self.stop_event.is_set():
                        break
                    self.publish(frame.to_ndarray(format='bgr24'))
            if not self.stop_event.is_set():
                raise RuntimeError('Video stream ended')
        except Exception as error:
            self.error = error

    def start(self):
        self.worker.start()

    def close(self):
        self.stop_event.set()
        self.worker.join(timeout=8.)


def wait_for_fresh_state(drone, timeout=3.):
    """DJITelloPy replaces the state dict for every incoming UDP packet."""
    previous = drone.get_current_state()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = drone.get_current_state()
        if state is not previous and 'bat' in state and 'h' in state:
            return state
        time.sleep(.05)
    raise RuntimeError('No fresh telemetry on UDP 8890; check Wi-Fi and firewall')


def hover(drone, seconds):
    state = wait_for_fresh_state(drone)
    if not 30 <= state['bat'] <= 100:
        raise RuntimeError('Hover test requires at least 30% battery')
    if state['h'] > 20:
        raise RuntimeError('Start the hover test with the drone on the ground')
    attempted = False
    try:
        # An unanswered takeoff may still execute. Always request landing even
        # when the SDK call raises before DJITelloPy sets its is_flying flag.
        attempted = True
        drone.takeoff()
        deadline = time.monotonic() + seconds
        last_state = drone.get_current_state()
        received = time.monotonic()
        while time.monotonic() < deadline:
            state = drone.get_current_state()
            now = time.monotonic()
            if state is not last_state:
                received, last_state = now, state
            if now - received > 2.:
                raise RuntimeError('Telemetry stopped; requesting landing')
            if state.get('bat', 0) < 25:
                raise RuntimeError('Battery below 25%; requesting landing')
            drone.send_rc_control(0, 0, 0, 0)
            time.sleep(.1)
    finally:
        if attempted:
            try:
                drone.land()
            except Exception as error:
                # UDP responses have no sequence IDs; do not treat a late
                # takeoff acknowledgement as proof that landing completed.
                drone.send_command_without_return('land')
                raise RuntimeError('Landing unconfirmed; observe the aircraft and intervene') from error


def load_detector(args):
    if args.model is None:
        return None
    if not args.model.is_file():
        raise FileNotFoundError(f'Weights missing: {args.model}. Download/train before joining Tello Wi-Fi.')
    import numpy as np
    from ultralytics import YOLO

    model = YOLO(str(args.model), task='detect')
    # Load/fuse/warm up before starting the stream or contacting the drone.
    model.predict(np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8),
                  imgsz=args.imgsz, device=args.device, conf=.3, verbose=False)
    return model


def view(drone, args, model):
    import cv2

    video = LatestVideo()
    stream_attempted = False
    try:
        if not args.no_display:
            cv2.namedWindow('Tello EDU — ground perception test', cv2.WINDOW_NORMAL)
        video.start()
        stream_attempted = True
        drone.streamon()
        started = time.monotonic()
        last_report, last_command, last_number = started, started, 0
        while time.monotonic() - started < args.seconds:
            now = time.monotonic()
            if video.error:
                raise RuntimeError(f'Video decoder failed: {video.error}') from video.error
            sample = video.latest()
            if sample is None:
                if now - started > 8.:
                    raise RuntimeError('No video on UDP 11111; use direct Tello Wi-Fi/AP mode')
            else:
                number, decoded_at, frame = sample
                if now - decoded_at > 2.:
                    raise RuntimeError('Decoded video is stale; ending ground test')
                if number != last_number:
                    last_number = number
                    began = time.monotonic()
                    result = None if model is None else model.predict(
                        frame, imgsz=args.imgsz, device=args.device, conf=.3, verbose=False)[0]
                    # This measures the host pipeline only. Camera encoding and
                    # Wi-Fi delay are unknown without an external timing target.
                    ready = time.monotonic()
                    metrics = {'decoded_frame': number, 'inference_ms': round((ready-began)*1000, 1),
                               'decode_to_result_ms': round((ready-decoded_at)*1000, 1),
                               'detections': 0 if result is None else len(result.boxes)}
                    if ready - last_report >= 1.:
                        print(json.dumps(metrics), flush=True)
                        last_report = ready
                    if not args.no_display:
                        image = frame.copy() if result is None else result.plot()
                        cv2.putText(image, f"HOST pipeline {metrics['decode_to_result_ms']} ms | q: quit",
                                    (12, 25), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 1)
                        cv2.imshow('Tello EDU — ground perception test', image)
            if not args.no_display and cv2.waitKey(1) & 0xff in (ord('q'), 27):
                break
            if time.monotonic() - last_command >= 5.:
                # SDK 2.0 compatible; do not rely on a newer keepalive command.
                drone.send_control_command('command')
                last_command = time.monotonic()
            time.sleep(.005)
    finally:
        try:
            if stream_attempted:
                drone.streamoff()
        finally:
            video.close()
            if not args.no_display:
                cv2.destroyAllWindows()


def duration(value):
    number = float(value)
    if not math.isfinite(number) or not 1 <= number <= 120:
        raise argparse.ArgumentTypeError('Duration must be between 1 and 120 seconds')
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='192.168.10.1')
    commands = parser.add_subparsers(dest='action', required=True)
    commands.add_parser('probe', help='Enter SDK mode and read SDK version and telemetry; no takeoff')
    viewer = commands.add_parser('view', help='Ground video/YOLO test; never takes off')
    viewer.add_argument('--model', type=Path, help='Existing .pt or exported detector; omit for raw video')
    viewer.add_argument('--device', default='cpu', help='cpu or CUDA device index, e.g. 0')
    viewer.add_argument('--imgsz', type=int, choices=(320, 416, 640), default=320)
    viewer.add_argument('--seconds', type=duration, default=30.)
    viewer.add_argument('--no-display', action='store_true', help='Print timing without a GUI')
    flight = commands.add_parser('hover', help='PHYSICAL FLIGHT: take off, hover, land; no search mission')
    flight.add_argument('--seconds', type=duration, default=5.)
    args = parser.parse_args(argv)
    if args.action == 'hover' and args.seconds > 10:
        parser.error('The initial hover test is limited to 10 seconds')
    model = load_detector(args) if args.action == 'view' else None
    from djitellopy import Tello

    # No automatic repeated takeoff if an acknowledgement is lost.
    drone = Tello(host=args.host, retry_count=1)
    try:
        drone.connect()
        if args.action == 'probe':
            state = wait_for_fresh_state(drone)
            print(json.dumps({'sdk': drone.query_sdk_version(), 'telemetry': state}, default=str, indent=2))
        elif args.action == 'view':
            view(drone, args, model)
        else:
            hover(drone, args.seconds)
    finally:
        drone.end()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as error:
        print(f'Tello test failed: {error}', file=sys.stderr)
        sys.exit(1)
