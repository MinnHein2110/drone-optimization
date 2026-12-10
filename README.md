# opt.py version 3.3: any fully actuated multirotor

One config file describes the drone and the job; `opt.py` searches rotor positions and thrust axes.
Version 3.1 is faster, scores mixed rotors and tight clearances more fairly, refines results along the
edges of the rules, and exports a mixer table and a simulator model. What changed and why: `CHANGELOG.md`.
Version 3.2 adds the fixes from the December code review. Version 3.3 adds four goals: fault tolerance, agility,
contact force and tilt range (top of `CHANGELOG.md`).
To score designs exactly as version 3.0 did, add the settings in `tests/legacy_v30.yaml` to your config.

```
python opt.py                                        # the original 8-rotor omnidirectional drone
python opt.py --config examples/mixed_lift_steer.yaml
python opt.py --config my.yaml --fast --seed 1       # quick, repeatable trial run
python opt.py --config my.yaml --evaluate drone_opt_results.json   # re-score saved designs, no search
python tests/run_checks.py                           # all checks (about 6 minutes)
python tests/run_checks.py --old old_opt.py          # also reproduce an earlier version (v2 or v3.0)
```

Needs `numpy scipy numba pyyaml` (and `plotly` for `--plot`).

## What you can now describe

| You want | Setting |
|---|---|
| Different motors and props on one drone | `rotor_types` + `rotors.layout` (or a `count:` per type) |
| An upright drone instead of an omnidirectional one | `hover_check.attitude_cap_deg` (180 = every angle, 20 = up to 20° from upright) |
| Something other than balance to maximize | `goal.objective`: `balance`, `margin`, `payload`, `side_force`, `efficiency`, `compact`, `fault_tolerance`, `agility`, `contact_force`, `tilt_range` |
| The best one-motor-out behaviour, not just a pass | `goal.objective: fault_tolerance` |
| Fast turning about every axis | `goal.objective: agility` (angular acceleration while hovering; counts inertia) |
| Pressing a probe or tool against a surface | `goal.objective: contact_force`, `goal.contact_point`, `goal.contact_direction` |
| An upright drone that can lean as far as possible | `goal.objective: tilt_range` |
| Off-centre parts: payload, camera, second battery | `components` (boxes with size, position, mass) and `hub.position` |
| A zone that must stay empty (camera view, landing gear) | a component with `mass: 0` |
| One-way motors that never go below an idle thrust | `motor.max_thrust_reverse: 0`, `motor.idle_thrust` |
| A ducted fan | `wake.contraction: 1.0`, duct height as `propeller.thickness`, its own thrust and mass |
| Thrust from propeller data instead of a typed number | `propeller.thrust_coeff`, `propeller.power_coeff`, `motor.max_rpm` |
| Rotors of one type limited to near-vertical, or to a radius band | that type's `geometry: {tilt_range_deg, radius_min, radius_max}` |
| Wind or contact force held back | `hover_check.side_force_reserve` |
| Steering reserve on all three axes at once | `hover_check.torque_reserve_mode: all_axes` |
| Still flies with any one motor stopped | `requirements.motor_failure` |
| Flight time and size limits | `power.battery_wh`, `requirements.min_flight_time_min`, `requirements.max_tip_radius` |
| Still controllable after dropping the payload | `hover_check.min_weight_factor` |
| Arms stiff enough (no wobble near the control bandwidth) | `arm.wall_thickness`, `arm.youngs_modulus`, `requirements.min_arm_frequency_hz` |

Every setting is explained in `drone_config.yaml`. A rotor type lists only what differs from the
top-level `propeller`, `motor`, `arm`, `wake` and `geometry` sections.

## What differs between a small motor and a big fan, and where it goes

| Difference | Used for | Setting (per rotor type) |
|---|---|---|
| Propeller diameter, disc height | collisions, wake size, power | `propeller.diameter`, `thickness` |
| Motor size | collisions | `motor.diameter`, `height` |
| Mass | total mass, centre of mass, inertia | `propeller.mass`, `motor.mass` |
| Maximum thrust, forward and reverse | what the drone can push and twist | `motor.max_thrust_forward`, `max_thrust_reverse` |
| Idle thrust of one-way motors | steering authority when lightly loaded | `motor.idle_thrust` |
| Drag torque per newton (grows with diameter) | yaw torque | `propeller.drag_torque_coeff` (scaled with diameter if not given) |
| Wake length, near-field length | airflow rules | `wake.length`, `near_field_length` (scaled with diameter if not given) |
| Wake contraction (open prop or duct) | airflow rules | `wake.contraction` |
| Wake air speed | how much a wake hit counts | from thrust and disc area (`wake.strength_scaling`) |
| Hover efficiency | power, flight time | `propeller.figure_of_merit`, `motor.efficiency` |
| Arm tube | mass, collisions, stiffness | `arm.diameter`, `linear_density`, `wall_thickness`, `youngs_modulus` |
| Where it may sit and point | search bounds | `geometry.radius_min/max`, `tilt_range_deg` |
| Response time | reported only | `motor.time_constant` |

The run prints a rotor table first, showing the values each type actually gets, including anything
scaled or derived.

## Outputs

| File | Contents |
|---|---|
| `<prefix>_results.txt`, `.json` | every metric, per-rotor table, inertia tensor, wrench and allocation matrices |
| `<prefix>_mounts.csv` | position, axis, spin, arm length and angles of every rotor (for CAD) |
| `<prefix>_mixer.csv` | each rotor's force and torque per newton, and its row of the thrust allocation matrix (for the flight-controller mixer) |
| `<prefix>_best.urdf` | the best design for simulators: mass, inertia, hub, boxes, arms, and one joint per rotor with z along the thrust axis |
| `<prefix>_config_used.yaml` | the exact settings of the run |

The report always lists payload capacity, side force, angular acceleration, contact force (at
`goal.contact_point`), hover power, the one-motor-out table and the arm stiffness numbers, and the tilt range for
upright drones, whatever the goal was. With `--plot` it also saves a 3D view.

## Limits of the model

- Fully actuated layouts only: at least 6 rotors with independently placed thrust axes. A standard
  quadcopter with all rotors pointing up is not covered.
- Static: what forces and twists are possible, not how the drone flies. Motor response time is reported
  but not used; top speed, drag and controller behaviour are not modelled. The URDF export is the way
  to test flight behaviour in a simulator.
- Hover power is momentum theory. Use it to compare designs; check absolute numbers on a thrust stand.
- Boxes are axis-aligned. Arms run straight from the origin to each motor; arm stiffness assumes a round
  tube clamped at `arm.hub_radius`.
- Rotor types are assigned to rotors in the config; the search places them but does not choose how many
  of each type to use.
- `tests/run_checks.py` compares the capability maths with LP solves, not with flight data.

## Repository layout

- `opt.py`, `drone_config.yaml`, `examples/`, `tests/`: the current optimizer (version 3.3).
- `legacy_v1/`: the original version 1 optimizer with its check, visualization and STL scripts and its saved
  results, kept as they were. Those scripts read version 1 files and carry their own constants, so run them from
  inside `legacy_v1/`.
