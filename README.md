# opt.py version 3.13: any fully actuated multirotor, with real motor, propeller and battery data

One config file describes the drone and the job; `opt.py` searches rotor positions and thrust axes.
Version 3.1 is faster, scores mixed rotors and tight clearances more fairly, refines results along the
edges of the rules, and exports a mixer table and a simulator model. What changed and why: `CHANGELOG.md`.
Version 3.2 adds the fixes from the December code review. Version 3.3 adds four goals: fault tolerance, agility,
contact force and tilt range. Version 3.4 works out the rotor numbers from real parts with PyThrust (motor
constants, a propeller data file, a battery model), adds the `flight_time` goal, and adds `parts.py`, which picks
motors, propellers and batteries for a layout. Version 3.5 takes the parts by the names printed on them
(`prop: "APC 13x6.5E"`, `pack: "6S 5000mAh 50C 750g"`): the propeller is found in the UIUC wind-tunnel tests,
APC's own files and your test tables, the sources are compared, and the report says which one is used and how far
they disagree. Version 3.6 fixes the errors a review found: **CW and CCW were swapped in the exported tables**, the default
job now keeps 30% spare thrust, max thrust respects the battery's cutoff voltage, and the final refinement is much
better. Version 3.7 counts the thrust a rotor loses when it sits in another rotor's air stream (`wake.thrust_loss`).
Version 3.8 picks the battery from the motor data and sizes the centre hub around it (`battery.pack: auto`, see below).
Version 3.9 times a drone for every angle on its cheapest hover side, not on the average of six (`power.hover_attitude`).
Version 3.10 makes the thrust table and the ESC size from the names of the motor and the propeller (`thrust_table: auto`, see below); since 3.11 that
estimate and the ESC margin are learned from real tests, without typed-in corrections.
Some older designs are no longer valid: re-score them with `--evaluate` (top of `CHANGELOG.md`).
To score designs with the settings of an earlier version, add `tests/legacy_v38.yaml`, `legacy_v36.yaml`, `legacy_v35.yaml` or `legacy_v30.yaml`.

```
python opt.py                                        # the original 8-rotor omnidirectional drone
python opt.py --config examples/mixed_lift_steer.yaml
python opt.py --config my.yaml --fast --seed 1       # quick, repeatable trial run
python opt.py --config my.yaml --evaluate drone_opt_results.json   # re-score saved designs, no search
python opt.py --config examples/pythrust_hex13.yaml  # real parts: APC 13x6.5E props, 440 Kv motors, 6S4P pack
python parts.py --config examples/pythrust_hex13.yaml --catalog examples/parts_catalog_example.yaml
                                                     # which motor / prop / battery suits that layout
python autosize.py --config examples/auto_battery_5inch.yaml   # battery and hub from the motor data, no search
python thrust.py --motor "BrotherHobby LPD 2306.5 2000KV" --prop "Gemfan 513D 5.1x3.5x3 3D"   # thrust table from the names
python thrust.py --list "V2306"                      # the real tests in the data file
python thrust.py --compare                           # how good the estimate is on tests it has never seen
python lookup.py "APC 13x6.5E"                       # which data a propeller name finds, and how the sources compare
python tests/run_checks.py                           # all checks (about 5 minutes on 4 cores)
python tests/run_checks.py --same v3_7/opt.py        # also compare with an earlier version (3.3 to 3.7)
```

Needs `numpy scipy numba pyyaml` (and `plotly` for `--plot`). PyThrust is included in `pythrust/`, so nothing else
needs installing. Propeller data is not included: the first config that names a propeller downloads APC's files
(8 MB, once) and the UIUC index (4 web pages, once) into `~/.drone_opt/data` (Windows:
`C:\Users\<you>\.drone_opt\data`; or set `DRONE_OPT_DATA`), and each UIUC test file (under 1 kB) when it is needed.
After that it works offline.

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
| Real parts: thrust, drag torque, power and response time from the motor, the prop and the battery | `propulsion` (`prop: "APC 13x6.5E"` or a prop file + motor Kv, max current, resistance, no-load current), `battery` |
| A propeller by its name, from the most trustworthy data | `propulsion.prop`, `prop_source` (auto: your test > UIUC test > APC calculation), `prop_strict` |
| Your own thrust-stand or maker table for a propeller | a CSV in `prop_data/` next to the config (or `propulsion.prop_data_dir`); format in `lookup.py` |
| A battery by its label | `battery.pack: "6S 5000mAh 50C 750g"` (generic LiPo / Li-ion curves; the weight goes into the hub) |
| The battery chosen for you, for a wanted flight time | `battery.pack: auto`, `battery.auto.flight_time_min` |
| A hub just big enough for the battery and electronics | `hub.size: auto`, `hub.mass: auto`, `hub.contents` |
| Power and thrust from the motor maker's test table | `propulsion.thrust_table` (CSV) |
| The thrust table made for you from the names of the motor and the propeller, 3D propellers too | `propulsion.thrust_table: auto`, `motor`, `prop` |
| The ESC size worked out for you | `propulsion.esc_max_current: auto` (see the ESC line of the report) |
| A battery with voltage sag, a cutoff voltage and a current limit | `battery.pack`, or `battery.cell_file`, `series`, `parallel` (its mass goes into the hub) |
| The longest hover on the battery | `goal.objective: flight_time` |
| Hover time as an average over the sides instead of on the best side | `power.hover_attitude: average` |
| The heaviest payload that still leaves a hover time | `goal.objective: payload` + `requirements.min_flight_time_min` |
| Which motor, propeller and battery to buy for a layout | `python parts.py --config ... --catalog my_parts.yaml` |
| Rotors of one type limited to near-vertical, or to a radius band | that type's `geometry: {tilt_range_deg, radius_min, radius_max}` |
| More or less spare thrust | `hover_check.weight_margin` (1.3 = 30% to spare); the report says how much weaker the motors may be |
| A drone with reversible motors and propeller data | `motor.max_thrust_reverse` above 0, `propulsion.reverse_thrust_ratio` (measure it if you can) |
| Wind or contact force held back | `hover_check.side_force_reserve` |
| Steering reserve on all three axes at once | `hover_check.torque_reserve_mode: all_axes` |
| Still flies with any one motor stopped | `requirements.motor_failure` |
| Flight time and size limits | `power.battery_wh`, `requirements.min_flight_time_min`, `requirements.max_tip_radius` |
| Still controllable after dropping the payload | `hover_check.min_weight_factor` |
| Arms stiff enough (no wobble near the control bandwidth) | `arm.wall_thickness`, `arm.youngs_modulus`, `requirements.min_arm_frequency_hz` |

Every setting is explained in `drone_config.yaml`. A rotor type lists only what differs from the
top-level `propeller`, `motor`, `arm`, `wake` and `geometry` sections.

## The thrust table and the ESC, from the names of the parts

```yaml
propulsion:
  thrust_table: auto
  motor: "BrotherHobby LPD 2306.5 2000KV"        # maker, model, KV
  prop: "Gemfan 513D 5.1x3.5x3 3D"               # diameter x pitch x blades in inches; 3D = pushes both ways
  motor_rated_voltage: 22.2                      # 6S
  esc_max_current: auto
  known_tests: ["HQ 5x4.3x3, 23.5 V, 1800 g, 46 A"]   # optional: full-throttle tests of this motor with any propeller
```

`thrust.py` looks in `data/motor_tests.csv` (1609 real tests, each with its link). If this motor was tested with this propeller, that test is used. If not, it
makes an **estimate** and says so (`thrust_model.py`):

1. Physics: one set of ten numbers, fitted to all tests, says how thrust and torque follow from a propeller's diameter, pitch and blades, and how far a motor slows
   down under load. An overloaded motor needs no special rule: its winding resistance under load comes out about twice the printed cold one.
2. Correction: what the physics misses is learned from the tests (Gaussian process). A test counts more the more it is like your pair: size, pitch, blades, KV,
   volts, weight, load, and the same motor, maker, propeller or test bench. How much each of these matters is learned too.
3. How sure: whole motor families are hidden and estimated, and the code counts how far off it was. The error in the report comes from that count.
4. ESC: amps at full throttle on a full battery x a margin from the same count, rounded up to a size that is sold. The margin is big enough in 98% of the cases
   (`propulsion.esc_confidence`): about 1.16 x for a tested pair, 1.42 x for the 513D on the LPD motor (1.11 x once that pair has a known test). Compare the
   size with the *continuous* rating, not the burst one.
5. 3D propeller: PyThrust calculates a normal and a symmetric blade of this size; the ratio is applied to the normal one. The blade shape is assumed.

### One or two known tests of your motor (version 3.12)

Most of the error is the same for every propeller on one motor: something about that motor that its printed data does not show. So a single full-throttle test of it,
from a shop page or a thrust stand, corrects the estimate for other propellers too: type it in `known_tests` or as `--known "HQ 5x4.3x3, 23.5 V, 1800 g, 46 A"`.
Nine of ten locked-away tests of version 3.12 were within (the same tests in each pair of columns; the known tests came from the same bench or maker's table):

| | no test | 1 known test | no test | 2 known tests |
|---|---|---|---|---|
| Full-throttle thrust | 25% | 11% | 25% | **9%** |
| Full-throttle amps | 33% | 16% | 32% | **15%** |
| Power at 40% thrust | 39% | 23% | 38% | **25%** |
| tests | 388 | 388 | 352 | 352 |

On the independent bench alone, with two: 7%, 11% and 12% (16%, 28% and 11% without). One test of the very pair fixes full throttle and leaves 11% (bench) to 23% (makers)
in power at 40% thrust. Three or more throttle steps of the very pair are a real test table: give them as `thrust_table` and nothing is estimated.

On the newer locked-away tests (186, mostly larger motors) one known test brings thrust from 26% to 16% and amps from 31% to 21%; power at 40% and 20% thrust gets no better there.

From printed data alone 10% cannot be reached with these tests. Two propellers of the same printed size on the same motor and bench already differ by up to 12% in
thrust and 17% in amps (nine of ten of 149 pairs). Trained neural networks (physics-informed and plain) and decision trees were compared with the method used here, every
motor hidden from the training: nine of ten within 18 to 29% in thrust and 25 to 40% in amps, against 17% and 23% here.

What was learned is kept in `data/thrust_model.json`. Add a test to `data/motor_tests.csv` and the next run learns again by itself (about three minutes).

How far off it is without a known test. 187 tests of 18 whole motor families, picked by chance, were locked away in `data/unseen_tests.csv` before 3.13 learned anything.
Both versions estimated the same tests. Most are Cobra and Scorpion motors for 6 to 16 inch propellers, which the old data hardly had; only 15 are 5 inch:

| Locked-away tests (half within / nine of ten within) | 3.12 | 3.13 |
|---|---|---|
| Full-throttle thrust (187 tests) | 19% / 43% | **12% / 26%** |
| Full-throttle amps (187) | 18% / 43% | **14% / 31%** |
| Power at 40% thrust (32) | 12% / 40% | **9% / 21%** |
| Power at 20% thrust (21) | 16% / 21% | 12% / 23% |

**For 5-inch propellers on 6S, more tests changed little at full throttle** (motor family hidden, 384 tests: thrust 16% before and 17% now, amps 18% both, nine of ten) and on the
independent bench (251 tests, 24 motors: thrust 16% both, amps 28% and 27%). What did change is the **power at light load**, where a drone hovers. The old curve below 40% thrust
was 22% too low at 20% thrust (188 tests with the motor family hidden, middle error; nine of ten within 32%). Now that power is learned too: 4% too low, nine of ten within 21%.

With only the one test hidden (the motor was tested with other propellers) it is 2% / 8% in thrust, and 7% / 20% with the whole family hidden
(`python thrust.py --check`). `python thrust.py --compare` repeats the locked-away part, split by size and maker, and compares your own tests with
`--compare my_tests.csv`. Still weak: propellers under 4.5 inch. The independent bench's numbers are not in this repository (no reuse licence).

3D propellers: none of these tests is of one. The only published numbers: 12.6 N maximum for the 513D on this motor (voltage not given; the estimate is 12.2 N at 21 V
and 14.0 N at 23.4 V), and a quadcopter that used 14 to 26% more power in hover than estimated, electronics included.

Your own thrust-stand numbers are better than any of this: put them in a CSV and give its name as `thrust_table`, or add rows to `data/motor_tests.csv`.
A normal propeller spun backwards is a different matter: two measured ones (`data/reverse_tests.csv`) gave 0.4 and 0.6 x their forward thrust for the same
torque, less than the default `reverse_thrust_ratio` of 0.73.

## The battery and the hub, from the motor data

```yaml
propulsion: {thrust_table: my_motor.csv, motor_kv: 1750, motor_max_current: 34.6, motor_rated_voltage: 22.2}
battery:    {pack: auto, auto: {flight_time_min: 10}}
hub:        {size: auto, mass: auto}
```

`autosize.py` works every pack of `data/battery_packs.csv` through (373 real packs with the maker's weight and size, one or
two side by side): hub box, total mass, max thrust with the pack nearly empty, strength at the worst angle, hover power,
minutes. The four depend on each other, so they are worked out together. It takes the lightest pack that reaches the wanted
time. If none does, it says so, takes the pack with the longest flight and names the longest time any amount of battery could give.
opt.py does this once when it loads the config (20 seconds to 1.5 minutes, depending on how many packs have
the right cell count), then searches as before.

Before the search the layout is not known, so a typical one stands in. After the run the choice is repeated with the layout
that was found, and the report says when another pack is now better: set `battery.auto.layout_from` to the results file.

What the numbers are worth:

- **Power** is as good as the propeller data. With the maker's table the solver gives the maker's watts back; calculated
  propeller files were about 1.6 times too optimistic for a 5-inch FPV motor.
- **Printed motor constants are much worse than a test table.** Against the makers' own thrust tests (10 motor + propeller sets) the numbers from Kv,
  resistance and a propeller name gave 6% to 37% too little power and 1.3 to 1.7 times too much full-throttle thrust. Typed
  efficiencies (`power.figure_of_merit` x `motor_efficiency`, 0.52 in the example) are 1.3 to 1.8 times too good for 5-inch propellers.
- **3D (symmetric) propellers** need roughly 40% more power than normal ones for the same thrust. The table of a normal
  propeller does not know that: on the best side 7.7 minutes becomes about 5.6.
- **A flight-time job up to a tilt limit below 90 degrees** counts the power while standing upright. Holding the tilt costs more.
- **Pack resistance** decides how strong small packs are. 19 packs have values from an independent bench
  (https://batt.rotorama.cz/en). Other LiPo packs labelled 100C or more get 8 mOhm Ah / capacity, typical of the 16 race packs
  measured there; the rest get opt.py's general estimate. Put your own measurement in `cell_mohm`.
- **C ratings** on labels are far too high for a whole flight. That bench found about 35C for race packs labelled 150C and 4C for
  Li-ion, so hover may not draw more than that. Where the bench measured the pack itself (`steady_a`), that value is used. Semi-solid packs are limited to the maker's 3C.
- **Real packs** differ by a few percent from their data sheet. Weigh and measure yours, and leave room for plugs. The bench found
  about 5% less capacity than the label on average (up to 12%); the minutes here use the label.
- **Too good to be true:** a long list makes it likely that the pack with the most optimistic label wins. 50 packs whose printed
  numbers promise more energy per kg than packs that were really weighed are therefore kept in `data/battery_packs_to_check.csv`, which
  is not read. Weigh one, and move its row to the main list if the numbers hold.
- **Price and stock** (columns `price`, `currency`, `stock`) were read on 29 Dec 2026 and 1 Jan 2027 and only help you to find the pack. They do not
  change the choice.
- Reverse thrust and its power stay estimates (`propulsion.reverse_thrust_ratio`, `power.reverse_power_factor`).

`parts.py` does the same for several motors and propellers: write `batteries: auto` in the catalog.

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
| Thrust lost in another rotor's stream | every check that uses max thrust | `wake.thrust_loss`; propeller pitch from `propulsion.prop` or `propeller.pitch` |
| Wake air speed | how much a wake hit counts | from thrust and disc area (`wake.strength_scaling`) |
| Hover efficiency | power, flight time | `propeller.figure_of_merit`, `motor.efficiency`, or PyThrust's power curve (`propulsion`) |
| Arm tube | mass, collisions, stiffness | `arm.diameter`, `linear_density`, `wall_thickness`, `youngs_modulus` |
| Where it may sit and point | search bounds | `geometry.radius_min/max`, `tilt_range_deg` |
| Response time | reported, URDF | `motor.time_constant`, or from the motor, prop and rotor inertia (`propulsion`) |

Spin: `+` or `+1` is a propeller that turns CCW, `-` or `-1` one that turns CW, seen from the side it pushes towards. That
is PX4's rule too (positive moment coefficient = CCW).

The run prints a rotor table first, showing the values each type actually gets, including anything
scaled or derived.

## Outputs

| File | Contents |
|---|---|
| `<prefix>_results.txt`, `.json` | every metric, per-rotor table, inertia tensor, wrench and allocation matrices |
| `<prefix>_mounts.csv` | position, axis, spin, arm length and angles of every rotor (for CAD) |
| `<prefix>_mixer.csv` | each rotor's force and torque per newton, and its row of the thrust allocation matrix (for the flight-controller mixer) |
| `<prefix>_best.urdf` | the best design for simulators: mass, inertia, hub, boxes, arms, and one joint per rotor with z along the thrust axis |
| `<prefix>_config_used.yaml` | the exact settings of the run, with the command-line values and the seed: `--config` this file repeats it |
| `<prefix>_propulsion.json` | with propulsion data: PyThrust's numbers for each rotor type (full throttle, curve points, fit) and the battery (flight-time table) |
| `<prefix>_eval_results.json`, `_eval_mounts.csv`, `_eval_mixer.csv` | with `--evaluate`: the re-scored designs and their tables |
| `<prefix>_results_<date>-<time>.json` | the results of the run before, kept |
| `<prefix>_parts/` | from `parts.py`: one ready-to-run config per tried combination, opt.py outputs, `parts_ranking.csv` |

The report always lists payload capacity, side force, angular acceleration, contact force (at
`goal.contact_point`), hover power, the one-motor-out table and the arm stiffness numbers, and the tilt range for
upright drones, whatever the goal was. With `--plot` it also saves a 3D view.

## Limits of the model

- Fully actuated layouts only: at least 6 rotors with independently placed thrust axes. A standard
  quadcopter with all rotors pointing up is not covered.
- Static: what forces and twists are possible, not how the drone flies. Motor response time is reported
  but not used; top speed, drag and controller behaviour are not modelled. The URDF export is the way
  to test flight behaviour in a simulator.
- Hover power is momentum theory unless `propulsion` data is given. With data, it is PyThrust's steady-state
  motor + propeller + battery solution, which PyThrust's authors measured at about 8% on thrust and 7-11% on
  current against UIUC wind-tunnel tests of APC props; the fitted curve opt.py uses is reported with its error.
  The power numbers treat rotors as isolated: a rotor in another rotor's stream needs more power than reported. Reverse thrust is a fixed share of the forward thrust; the idle thrust stays typed.
- Thrust lost in other rotors' streams (`wash.py`) is an estimate: a jet formula plus a fit to 1140 wind-tunnel runs of
  4 to 11 inch propellers, tuned to one test of two propellers behind each other. For that case it is within 6% of the
  test; a second test (two small quadrotors) lost less than the `middle` setting says and fits `low`. No test was found
  for tilted or crossing streams, reversible rotors and ducted fans; the report says "rough estimate" or "not covered"
  there. It takes the worst case (every other rotor at full thrust), and it leaves out blocking by the frame, fast
  flight, the ground and the extra power.
- The hover check asks whether SOME split of the thrust does the job. A flight controller that only multiplies by the
  exported mixer table reaches less; the report shows how much, and good controllers re-share thrust at a limit.
- The drag torque is linear in thrust (`c_tau`); PyThrust's torque/thrust drifts a few percent over the thrust range.
- Propeller data sources disagree: for the APC 12-14 inch E props tested in UIUC volume 4, APC's calculated static
  thrust coefficient is 8-13% below the wind-tunnel test and the power for the same thrust 15-18% above; for an
  11x7E from volume 1 it is the other way round (5%). The report shows this spread for every named propeller; trust
  max thrust and flight time only to about that much. A propeller without exact data falls back
  to another type or the nearest size, with a warning. A battery label gives a generic discharge curve and an
  estimated internal resistance; a measured cell file is better.
- Boxes are axis-aligned. Arms run straight from the origin to each motor; arm stiffness assumes a round
  tube clamped where it leaves the hub box.
- Rotor types are assigned to rotors in the config; the search places them but does not choose how many
  of each type to use.
- `tests/run_checks.py` compares the capability maths with LP solves, not with flight data.

## Repository layout

- `opt.py`, `drone_config.yaml`, `examples/`, `tests/`: the current optimizer (version 3.13).
- `thrust.py`, `data/motor_tests.csv`, `data/motor_specs.csv`: the thrust table from part names, and the real tests behind it (add your own rows).
- `autosize.py`, `data/battery_packs.csv`: the automatic battery and hub, and the list of real packs (add your own rows).
  `data/battery_packs_to_check.csv`: packs left out because their printed numbers look too good.
- `wash.py`: thrust lost in another rotor's air stream (the model, its sources and its limits are at the top of the file).
- `propulsion.py`: the link to PyThrust (max thrust, drag torque, power curve, response time, flight-time table).
- `lookup.py`: propeller names (APC, UIUC and your own data, compared), battery labels, motor estimates.
- `parts.py`: the parts finder.
- `pythrust/`: [PyThrust](https://github.com/Setuav/PyThrust) 0.7.0 by Setuav, Apache License 2.0, unchanged
  (see `THIRD_PARTY_NOTICES.md`). No propeller data is shipped (APC's terms do not allow passing its files on);
  see `THIRD_PARTY_NOTICES.md` for where the downloaded data comes from.
- The version 1 optimizer was removed in 3.4; it is in the git history (commit a0efcb8, folder `legacy_v1/`).
