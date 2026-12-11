# Testing a physical Tello EDU

The project now has a separate hardware test entry point:
[`scripts/tello_real.py`](../scripts/tello_real.py). It runs on your computer.
It supports connection/telemetry checks, ground video with optional YOLO, and
an explicit short takeoff–hover–land test. The search mission remains simulated.
These hardware paths have offline tests, but have not been tested on an aircraft.

## What the SDK actually allows

The official [SDK 2.0 guide](https://dl-cdn.ryzerobotics.com/downloads/Tello/Tello%20SDK%202.0%20User%20Guide.pdf)
describes a Wi-Fi text-command interface. The program stays on the computer;
there is no documented installation/upload API for arbitrary Python or YOLO on
the standard EDU. Its default network endpoints are:

| Purpose | Endpoint |
| --- | --- |
| Commands and replies | Drone `192.168.10.1:8889/UDP` |
| Telemetry | Computer `8890/UDP` |
| Video | Computer `11111/UDP` |

`command` enters SDK mode; `streamon` enables video. `takeoff` and `land` control
flight. `rc` sends four control channels; `stop` hovers. `emergency` stops motors
and is not a normal landing command. Movement commands use centimeters; `go`
and mission-pad commands cannot be replaced with simulator world coordinates.
The documented inactivity timeout is 15 seconds. Mission pads provide a local
reference only while detected; ordinary telemetry is not global XY localization.

The [SDK 3.0 guide](https://dl.djicdn.com/downloads/RoboMaster%20TT/Tello_SDK_3.0_User_Guide_en.pdf)
adds video resolution/bitrate/frame-rate controls and the TT expansion-controller
interface. Query `sdk?` on the actual drone before relying on newer commands.
The initial hardware script uses the SDK 2.0 command subset. It does not change
network mode, video settings or firmware.

## Prepare the computer before joining the drone network

The existing `robotics` container was inspected: Python 3.10, PyTorch, OpenCV
and Ultralytics are present; DJITelloPy and PyAV are missing. For a quick CPU
test using that environment, install only those two packages while online:

```bash
docker compose -f docker/compose.yaml exec -T robotics \
  python3 -m pip install --user --no-deps djitellopy==2.5.0 av==13.1.0
```

After joining Tello Wi-Fi, these commands use the host-networked container:

```bash
docker compose -f docker/compose.yaml exec -T robotics \
  python3 /workspace/scripts/tello_real.py probe
docker compose -f docker/compose.yaml exec -T robotics \
  python3 /workspace/scripts/tello_real.py view \
  --model /workspace/models/yolo_pillar.pt --no-display --seconds 30
```

This path prints detection counts and timing without requiring X11 setup.
The Compose service currently has no NVIDIA GPU passthrough configuration.
For a visible camera window or GPU inference, the native environment below
is the more direct option.

Use Linux with Python **3.10 or 3.11** for the pinned project dependencies.
The current workspace host uses Python 3.14; do not install the older torch
pins into that interpreter. The project's Ubuntu container provides Python 3.10
as another option, but a host environment makes camera-window and GPU setup
more direct. Run these commands from the repository root, with internet access:

```bash
python3.10 -m venv /tmp/tello-test
source /tmp/tello-test/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.2.2 torchvision==0.17.2 \
  --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-tello.txt
```

This is the CPU baseline. For a compatible NVIDIA GPU/driver, install the
matching CUDA wheels instead of the CPU wheels. The pinned version's documented
CUDA 12.1 command uses `--index-url https://download.pytorch.org/whl/cu121`.
Newer GPU architectures may require a newer PyTorch/CUDA combination and separate
compatibility testing. See [PyTorch's version matrix](https://pytorch.org/get-started/previous-versions/).

Keep the detector weights locally. `models/yolo_pillar.pt` is the project's
simulator-trained pillar detector, not a validated real-world obstacle detector.
`models/yolov8n.pt`, if already downloaded, detects its general pretrained
classes; it does not inherit the pillar model's class or metric geometry.
The viewer refuses missing files before connecting, so it will not try to
download weights through the drone's network.

## Connect and test

1. Activate/update the aircraft through the official Tello app if necessary,
   then close the app. Manufacturer firmware-update instructions are in the
   [Tello EDU FAQ](https://www.ryzerobotics.com/tello-edu/faq).
2. Turn on the drone and connect the computer's Wi-Fi to its `TELLO-…` network.
   Keep that connection even if the desktop reports no internet. Use direct AP
   mode for the first test; router/station video behavior depends on firmware.
3. Stop other Tello apps/scripts that might own the UDP ports. If a firewall is
   active, permit the Tello command replies, telemetry and video on the ports above.
4. In the activated Python environment, run the following stages separately.

Connection check, with no takeoff:

```bash
python scripts/tello_real.py probe
```

It prints SDK version, battery, height and the other received telemetry fields.
No response usually means the Wi-Fi route is wrong, another controller is
running, or UDP is blocked. Never continue to flight if telemetry is missing.

Ground camera test, with no takeoff:

```bash
python scripts/tello_real.py view --seconds 30
```

Ground YOLO test on the actual front camera:

```bash
python scripts/tello_real.py view --model models/yolo_pillar.pt \
  --device cpu --imgsz 320 --seconds 30
```

Use `--device 0` only with working CUDA support. Press `q` or Escape to close;
`--no-display` prints timings without opening a window. Keep stationary tests
short and monitor aircraft temperature; the script never spins motors for cooling.

Only after the connection and camera tests work, use a clear, well-lit indoor
area with a textured floor, propeller guards and an operator ready to intervene:

```bash
python scripts/tello_real.py hover --seconds 5
```

**This command physically takes off.** It sends zero translation/yaw controls
and requests landing after five seconds. It requires fresh telemetry and at least
30% battery, and is limited to ten seconds. Lost telemetry, low battery,
Ctrl+C, and an unanswered takeoff all lead to a landing attempt. A lost Wi-Fi
link can prevent that request from reaching the drone; observe the actual
landing. This test does not perform YOLO-guided flight or the coverage mission.

## Latency and real onboard inference

The immediate setup is:

```text
Tello camera -> H.264/Wi-Fi -> computer decoder -> latest-frame slot -> YOLO
Tello flight controller <- SDK/Wi-Fi <- a separate control loop
```

The viewer continuously decodes video and overwrites a single decoded-frame
slot. Slow inference skips old decoded frames rather than building an inference
queue. The decoder still processes compressed reference frames. It stops on
missing/stale decoded video. The model warms up before any drone connection.
Ultralytics documents [prediction settings and BGR array input](https://docs.ultralytics.com/modes/predict/);
PyAV documents the [latency cost of frame threading](https://pyav.basswood.io/docs/stable/cookbook/basics.html#threading).

`inference_ms` covers the host prediction call; `decode_to_result_ms` starts
when a decoded BGR frame is published. Neither measures camera exposure,
onboard encoding, Wi-Fi or hidden decoder buffering. Measure actual camera-to-result
delay by filming a changing timer/LED and the result display together. Benchmark
320 against 640 pixels on real targets; smaller inputs can miss small objects.
CUDA or an exported [TensorRT engine](https://docs.ultralytics.com/integrations/tensorrt/)
can reduce inference time, but cannot remove the radio/encoding delay. Build
TensorRT engines for the target GPU/runtime and validate predictions again.

For **true inference carried by the aircraft**, a candidate hardware experiment is:

```text
Separate CSI camera -> Grove Vision AI V2 -> detections over I2C/UART
                                            -> ESP32 control bridge -> Tello
```

[Seeed's hardware documentation](https://wiki.seeedstudio.com/grove_vision_ai_v2a/)
describes an Ethos-U55 accelerator, YOLOv5/v8 support and local inference with
I2C/UART results. Its [custom-model workflow](https://wiki.seeedstudio.com/grove_vision_ai_v2_sscma/)
uses quantized, Vela-compiled `int8_vela.tflite` models. This is a hardware design
proposal, not a proven Tello payload or a direct conversion guarantee for
`yolo_pillar.pt`. Start with the vendor's supported small detector, then train
and validate on images from the added camera.

The Tello camera has no documented local frame API for an added board; give the
AI module its own camera to remove the video radio hop. A standard EDU would
need a control bridge; a TT expansion controller has a documented serial
command interface in SDK 3.0. Its ESP32 alone is not a practical runtime for this
PyTorch YOLOv8n model; [DJI documents it as a microcontroller](https://www.dji.com/robomaster-tt?from=nav&site=brandsite).

Before mounting anything, measure the complete camera/board/bridge/mount/power
mass and consumption, check center of gravity, then validate the mechanical and
flight envelope. No manufacturer-supported spare payload budget was established
in this review. Do not assume a Raspberry Pi or Jetson can be carried by a Tello.
If the required hardware cannot fit, use a drone designed for a companion computer.
Onboard detections still need a validated controller/localization system to
become autonomous coverage flight.

## Porting the search mission

`mission.py`, the waypoint planners and their nearest-entry choices can be
reused as planning components. Physical execution still needs:

- An SDK motion controller with measured feedback, calibrated coordinates,
  speed/acceleration limits and a watchdog, replacing Gazebo `set_pose`.
- A real XY pose source, such as calibrated mission-pad coverage, external
  tracking or separately validated visual localization; yaw/height alone are insufficient.
- Real camera calibration and pose/frame timing. The two simulated RGB views
  cannot be assumed to exist simultaneously on the real EDU. Ground coverage
  and blue-target color detection need a suitable real camera view.
- Real imagery and validation for the pillar detector and its ranging model;
  simulator approval in `yolo_pillar.json` does not authorize physical avoidance.

The added hardware test intentionally does not feed uncalibrated detections to
the simulated navigation controller or export its world-coordinate waypoints
as physical flight commands.
