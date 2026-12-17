"""Check consolidated mission and simulation commands offline."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from coverage_plan import coverage_lanes, rectangular_waypoints
import demo_mission
import mission


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'


class EntrypointTests(unittest.TestCase):
    def test_rectangle_preview_export_and_flight_use_same_route(self):
        # Exercise every nearest-entry orientation through the real CLI.
        for home in ((-7, -5), (7, -5), (-7, 5), (7, 5)):
            with self.subTest(home=home), tempfile.TemporaryDirectory() as directory:
                exported = Path(directory) / 'plan.json'
                preview = Path(directory) / 'plan.svg'
                args = ['--shape', 'rectangle', '--start-x', str(home[0]),
                        '--start-y', str(home[1]), '--altitude', '2',
                        '--plan-json', str(exported)]
                expected = rectangular_waypoints(coverage_lanes(2, 80), home, 2)
                with patch('mission.make_depth_source') as source, \
                        patch('mission.fly_waypoints') as fly, patch('builtins.print'):
                    mission.main([*args, '--preview', str(preview)])
                    source.assert_not_called()
                    fly.assert_not_called()
                    self.assertTrue(preview.is_file())
                    data = json.loads(exported.read_text())
                    self.assertEqual(data['waypoints'], json.loads(json.dumps(expected)))
                    self.assertEqual(data['legs'][0]['start'], list(expected[0][1][:2]))
                    mission.main(args)
                    self.assertEqual(fly.call_args.args[:3], (home, expected, 2))
                    plan = fly.call_args.kwargs['coverage_plan']
                    self.assertEqual(plan.legs[0].start, expected[0][1][:2])

    def test_gps_flight_resets_victim_and_exports_ground_estimate(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'gps.json'
            start = mission.gps_point(-7, -5, .09)
            mission.save_gps(path, start, {'position_xyz': [4, 3, .15]})
            data = json.loads(path.read_text())
            self.assertEqual(set(data), {'inicio_voo', 'vitima'})
            self.assertEqual(data['inicio_voo'], start)
            self.assertEqual(data['vitima'], {'latitude': -22.999972911,
                                              'longitude': -45.999960985, 'altura_m': 0})
            mission.main(['--dry-run', '--gps-json', str(path)])
            self.assertEqual(json.loads(path.read_text()), data)
            mission.save_gps(path, start)
            self.assertEqual(json.loads(path.read_text()), {'inicio_voo': start, 'vitima': None})

    def test_demo_subcommands_select_the_requested_mission(self):
        with patch('demo_mission.run_combined') as combined, \
                patch('demo_mission.run_go2') as go2:
            demo_mission.main(['combined'])
            combined.assert_called_once_with()
            go2.assert_not_called()
            demo_mission.main(['go2', '--distance', '3.5'])
            go2.assert_called_once_with(3.5)

    def test_demo_rejects_invalid_distance_before_motion(self):
        with patch('demo_mission.run_go2') as go2, patch('sys.stderr'):
            for distance in ('0', '-1', 'nan', 'inf'):
                with self.subTest(distance=distance), self.assertRaises(SystemExit) as error:
                    demo_mission.main(['go2', '--distance', distance])
                self.assertEqual(error.exception.code, 2)
            go2.assert_not_called()

    def test_shell_dispatch_without_starting_external_processes(self):
        # Capture argument arrays at the external process boundary; never start
        # Docker, Gazebo or the editor during these launcher checks.
        with tempfile.TemporaryDirectory() as directory:
            bin_dir = Path(directory)
            stub = (f'#!{sys.executable}\n'
                    'import json, os, sys\n'
                    'print(json.dumps([os.path.basename(sys.argv[0]), *sys.argv[1:]]))\n')
            for name in ('gz', 'docker', 'python3', 'bash'):
                executable = bin_dir / name
                executable.write_text(stub)
                executable.chmod(0o755)
            env = {**os.environ, 'PATH': f'{bin_dir}:{os.defpath}'}

            def run(script, *args):
                result = subprocess.run(['/bin/bash', str(SCRIPTS / script), *args],
                                        env=env, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                return [json.loads(line) for line in result.stdout.splitlines()]

            command = run('simulation.sh', 'run', '--headless')[0]
            # A host dispatch includes Docker arguments before the Gazebo command.
            gz_index = command.index('gz')
            self.assertEqual(command[gz_index:gz_index + 6], ['gz', 'sim', '-s', '-r', '-v', '4'])
            self.assertTrue(command[-1].endswith('/simulation/worlds/uav_ugv.sdf'))
            command = run('simulation.sh', 'demo', 'go2', '--distance', '3.5')[0]
            self.assertEqual(command[-3:], ['go2', '--distance', '3.5'])
            self.assertTrue(command[-4].endswith('/scripts/demo_mission.py'))
            command = run('simulation.sh', 'check')[0]
            self.assertIn('go2_edu', command[-1])
            self.assertIn('9002', command[-1])
            commands = run('zigzag.sh', '--draw', '--host', '0.0.0.0',
                           '--port', '9999', '--no-browser', '--altitude', '2')
            self.assertTrue(commands[0][1].endswith('/desenhar_perimetro.py'))
            self.assertEqual(commands[0][2:7],
                             ['--host', '0.0.0.0', '--port', '9999', '--no-browser'])
            self.assertEqual(commands[1][2:4], ['--shape', 'drawn'])
            self.assertEqual(commands[1][-2:], ['--altitude', '2'])


if __name__ == '__main__':
    unittest.main()
