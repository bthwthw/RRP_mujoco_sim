"""Interactive MuJoCo runner and simple joint-trajectory test interface."""
from pathlib import Path
import argparse
import csv
import time

import numpy as np

ROOT = Path(__file__).resolve().parent


def load_trajectory(path, model):
    data = np.genfromtxt(path, delimiter=',', names=True, dtype=float)
    if data.dtype.names != ('time', 'q1', 'q2', 'q3'):
        raise ValueError('CSV header must be: time,q1,q2,q3 (s, rad, rad, m)')
    data = np.atleast_1d(data)
    t = data['time']; q = np.column_stack([data['q1'], data['q2'], data['q3']])
    if len(t) < 2 or not np.all(np.isfinite(q)) or not np.all(np.isfinite(t)) or t[0] != 0 or np.any(np.diff(t) <= 0):
        raise ValueError('Trajectory requires finite values and strictly increasing times starting at zero.')
    if np.any(q < model.actuator_ctrlrange[:, 0]) or np.any(q > model.actuator_ctrlrange[:, 1]):
        raise ValueError('Trajectory contains values outside the configured limits.')
    return t, q


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trajectory', type=Path, help='CSV with time,q1,q2,q3; seconds, radians, radians, meters')
    parser.add_argument('--headless', action='store_true', help='Simulate without opening a viewer')
    parser.add_argument('--duration', type=float, default=2.0, help='Headless duration in seconds without a trajectory')
    parser.add_argument('--output', type=Path, help='Save measured joint and TCP positions as CSV')
    args = parser.parse_args()
    try:
        import mujoco
        import mujoco.viewer
    except ImportError:
        raise SystemExit('MuJoCo is not installed. Run: python -m pip install -r requirements.txt')
    model = mujoco.MjModel.from_xml_path(str(ROOT / 'robot.xml'))
    data = mujoco.MjData(model)
    if (model.nq, model.nv, model.nu) != (3, 3, 3):
        raise RuntimeError('Expected a 3-DOF RRP model with three actuators.')
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'pen_tcp')
    if tcp_id < 0:
        raise RuntimeError('Missing pen_tcp site.')
    traj = load_trajectory(args.trajectory, model) if args.trajectory else None
    if traj is not None:
        data.ctrl[:] = traj[1][0]
    duration = float(traj[0][-1]) if traj is not None else args.duration
    records = []
    print('RRP model loaded. q (rad, rad, m):', data.qpos, '| TCP (m):', data.site_xpos[tcp_id])
    def step():
        if traj is not None:
            times, values = traj
            data.ctrl[:] = [np.interp(data.time, times, values[:, i]) for i in range(3)]
        mujoco.mj_step(model, data)
        if args.output:
            records.append([data.time, *data.ctrl, *data.qpos, *data.site_xpos[tcp_id]])
    if args.headless:
        while data.time < duration:
            step()
        if not np.all(np.isfinite(data.qpos)):
            raise RuntimeError('Nonfinite simulation state.')
        print('Simulation completed:', data.qpos, '| TCP (m):', data.site_xpos[tcp_id])
    else:
        print('Use the Viewer Control panel to set q1, q2 and q3. Close the window to exit.')
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.lookat[:] = [0.1, 0, 0.09]
            viewer.cam.distance = 0.65
            viewer.cam.azimuth = 125
            viewer.cam.elevation = -25
            while viewer.is_running():
                start = time.perf_counter()
                step()
                viewer.sync()
                if traj is not None and data.time >= duration:
                    print('Trajectory finished. Close viewer to exit; final target is held.')
                    traj = None
                time.sleep(max(0, model.opt.timestep - (time.perf_counter() - start)))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['time','q1_ref','q2_ref','q3_ref','q1','q2','q3','tcp_x','tcp_y','tcp_z'])
            writer.writerows(records)
        print('Saved:', args.output)


if __name__ == '__main__':
    main()
