# HPMR SCARA RRP â€” MuJoCo prototype

## Status

Initial kinematic simulation scaffold. The four link groups contain all 33 CAD part occurrences. The original `final.STEP` assembly placements are used to reconstruct the reference pose; group membership is checked against `base.STEP` and `link1/2/3.STEP`.

**Current assets are exact STEP-tessellated meshes.** The original CAD exports were checked before regrouping the parts according to their physical motion. MuJoCo 4.2.0 has been used to validate loading, joint step responses, and the prismatic motion. Plastic/material masses, inertia, joint limits and ideal controller settings remain provisional.

## Run

From this directory in PowerShell:

```powershell
python -m pip install -r requirements.txt
python run.py --headless
python run.py
```

For manual testing with the native Viewer controls, run `python -m mujoco.viewer --mjcf=robot.xml`. Use the Control panel to set `q1_target`, `q2_target`, `q3_target`. Use `run.py` for programmatic trajectory playback instead.

To generate detailed meshes instead of the current CAD proxies:

```powershell
python -m pip install cadquery
python prepare_model.py --exact
python test_model.py
python run.py
```

If the exact mode is unavailable, restore the proxies with `python prepare_model.py --proxy`.

## Update parameters

Edit `config.json`, then run `python prepare_model.py --proxy` (or `--exact` if detailed meshes are available).

- `joint1.range`, `joint2.range`: joint limits in radians.
- `joint3.range`: mechanically derived translation limits in meters, positive downwards.
- `home`: initial joint value; the CAD assembly pose is the current zero reference.
- `mass_kg`, `com_m`, `diaginertia_kg_m2`: mass, body-local center of mass, principal diagonal inertia. If COM or inertia is `null`, a bounding-box estimate is used. All physical defaults are provisional, not measured.
- `damping`, `frictionloss`: joint friction parameters.
- `kp`, `kv`, `target_filter_s`, `forcelimit`: ideal servo stiffness, velocity feedback, target smoothing time constant, and force/torque bounds. These are tuned simulation-only values, not real DC motor identification. `gravity_compensation=1` on joint3 removes static slide sag for high-level simulation.
- `reference.pen_mount_offset_m`, `pen_length_m`, `pen_radius_m`: placeholder pen. Replace after the pen holder is built.
- `reference.drawing_plane_z_m`: drawing plane height.

`cad_info.json` records extracted CAD frame information and joint centers. The two revolute axes are identified from the shaft geometry, and the prismatic axis is defined as downward along world Z. Joint 1â€“2 horizontal axis distance is approximately 89.538 mm. The pen mount is a provisional estimate from the existing `union.ipt` geometry.

Coordinate convention: right-handed world frame, origin vertically below joint 1 on the bottom of the base, +X toward joint 2 in the CAD reference pose, +Z upward. CAD frame +Y corresponds to world +Z. Joint 1 and 2 rotate around +Z; Joint 3 translates along -Z. Joints 1 and 2 retain the CAD zero pose; joint 3 uses the selected raised endpoint as zero. This is not a verified hardware homing configuration.

Collision is disabled on the robot visual meshes by default; the model is intended for initial kinematic/trajectory testing. Do not interpret proxy geometry, placeholder masses, actuator gains, or provisional limits as verified hardware parameters.

## Trajectory interface

The MATLAB team can export CSV with `time,q1,q2,q3`, using seconds, radians, radians, and meters. Example:

```csv
time,q1,q2,q3
0,0,0,0
1,0.35,-0.30,0.005
2,0.55,-0.45,0.010
```

Run with:

```powershell
python run.py --trajectory path_to_trajectory.csv --output result.csv
```

Use `--headless` for batch testing. The output contains commanded/measured joint positions and the measured `pen_tcp` site position.

## Files

- `prepare_model.py`: CAD assembly parsing, group verification, mesh generation, MJCF generation.
- `robot.xml`: generated MuJoCo model.
- `config.json`: editable parameters.
- `cad_info.json`: CAD-derived geometry/reference metadata.
- `assets/`: generated link meshes.
- `run.py`: viewer, CSV trajectory interface and data logging.
- `test_model.py`: static checks without MuJoCo.

## Corrected prismatic assembly and tuning

- Link 2 includes the GA25-370 motor, pinion, motor mount, and guide parts: they rotate with joint 2 only.
- Link 3 includes only `cremallera1.ipt`, `SR0.5-100.ipt`, and `union.ipt` plus the simulated pen.
- The estimated combined mass of links 2 and 3 is preserved, redistributed as 0.27 kg and 0.08 kg respectively. Replace these with measured values when available.
- The target filter improves abrupt manual inputs; it may introduce lag in prerecorded trajectory playback.
- `python test_dynamics.py` checks step overshoot and verifies q3 translation.

## Joint 3 operating coordinates

The user selected 3.5–28.7 mm in the previous upward-positive rack-zero coordinate after visually checking the assembly. The new zero is the raised endpoint, and positive q3 is downward:

`q3_new = 0.0287 - q3_old` (meters), with `q3_new` in [0, 0.0252].

The full CAD mechanical and rack center-alignment envelopes are retained as reference measurements, not active control limits. The new operational range is inside both. The virtual pen top remains in the same mount; its length is automatically sized to reach the drawing plane at maximum q3. This is a provisional tool dimension, not a hardware measurement. In the Viewer, `home` is pen-up and `q3_max_down` is pen-down.
