# opt.py 3.13: more real tests, and the power at light load is learned too (Jan 2027)

- **1609 tests and 582 motors** to learn from (1032 and 385 before), each with its link. New: Cobra and Scorpion motors, an independent bench (StrawsonDesign, MIT), more maker tables from
  ligpower.com and rotorama.com, and all throttle steps of the BrotherHobby LPD 2306.5 (2000KV and 2450KV) with an HQ 5.1x4.1x3. The 3.12 locked-away maker tests are learned from now.
- **A fault the new tests showed: power at light load was too low.** Below 40% thrust the curve came from one learned point; at 20% thrust, where a drone with 1.3 x to spare at the worst
  angle hovers, 5-inch estimates were 22% too low in the middle. The power at 20% thrust is now learned like the others: 4% too low (motor family hidden).
- **New locked-away tests** (`data/unseen_tests.csv`, 187 tests, 18 motor families the data did not have): full-throttle thrust nine of ten within 26% (3.12: 43%), amps 31% (43%), power at 40%
  thrust 21% (40%). For 5-inch propellers on 6S full throttle is as good as before, not better.
- Tests of a bench that is not the maker's count as that bench (note "bench: NAME"). Motor families are read from the name as printed, so "XING2 2207" is a 2207. The volts of a rated battery come
  from the middle maker, not the middle test, so one maker with many tests does not move them.
- No thrust table of a 3D propeller was found. The 513D quadcopter used 14 to 26% more power in hover than estimated (3.12: 6 to 15%): that motor's estimate went down.
- `examples/my_drone.yaml`: same battery, 7.8 minutes before a search (8.1), full throttle on a full battery 39 A, ESC 60 A as before.

Estimated thrust tables change a little; a typed table or a pair that was tested gives the same as in 3.12 apart from the ESC margin.

# opt.py 3.12: known tests of your own motor correct the estimate (Jan 2027)

- **`propulsion.known_tests`** (and `thrust.py --known`): type one or two full-throttle tests of your motor with any propeller, "HQ 5x4.3x3, 23.5 V, 1800 g, 46 A".
  The estimate moves by as much as the error at that test says about your propeller; how much that is was learned from the data, not typed in.
- On locked-away tests, nine of ten are within 9% in full-throttle thrust with two known tests (25% without), 15% in amps (32%) and 25% in power at 40% thrust (38%).
  With one: 11%, 16%, 23%. `python thrust.py --compare --tests-known 1` repeats the maker part.
- **Trained models were compared**: physics-informed neural network, plain neural network, decision trees, each with every motor hidden from its training. None was better,
  so none was added. The scripts are not part of the code.
- **The stated error and the ESC margin were too small in 3.11 for a motor that has other tests**: the count came from motors without any. They now have their own count. For the 513D
  on the LPD motor the margin is 1.37 x instead of 1.27 x, so 55.2 A is needed and the next size is 60 A (3.11: 51 A, size 55 A).

Without known tests the thrust table is the same as in 3.11.

# opt.py 3.11: the thrust and ESC estimate is learned from tests, not typed in (Jan 2027)

- **No hand-set corrections**: the trends, the table of typical errors, the volts factor and the fixed 20% for the ESC are gone. `thrust_model.py` fits the physics of
  a motor and a propeller to all tests and learns the rest from how alike two parts are. There is no rule for small propellers or overloaded motors.
- **More to learn from**: 1032 tests and 385 motors (585 and 241 before), the new ones from FPV-DB (CC BY 4.0).
- **ESC margin from counted errors**: big enough in `propulsion.esc_confidence` % of the cases (98 unless you type another). It is smaller for a tested pair and larger
  for parts nobody tested.
- **Reports state the error of your pair**, not one number for all.
- On 426 locked-away tests: nine of ten within 25% in full-throttle thrust (35% before), 33% in amps (50%), 36% in power at 40% thrust (45%); the ESC was too small in
  0.9% (8.2%). The middle error hardly moved: 9% in thrust (10%), 7% in power at 40% (6%), 10% in amps (16%).
- `data/unseen_tests.csv` now holds only the 181 locked-away maker tests (629 before; the others are learned from), 175 of which give an estimate.
- Learning takes about a minute and only happens when `data/motor_tests.csv` or `data/motor_specs.csv` changes; the result is kept in `data/thrust_model.json`.
- `examples/my_drone.yaml`: same battery, 8.1 minutes before a search (7.8), full throttle on a full battery 40 A (32 A), ESC 55 A (40 A).

A typed thrust table or propeller name gives the same flight numbers as in 3.10; only the suggested ESC size can differ.

# opt.py 3.10: the thrust table and the ESC size from the names of the parts (Jan 2027)

Until now somebody had to make the thrust table by hand. Now you type the names printed on the motor and the propeller:

```yaml
propulsion:
  thrust_table: auto
  motor: "BrotherHobby LPD 2306.5 2000KV"
  prop: "Gemfan 513D 5.1x3.5x3 3D"
  esc_max_current: auto
```

- **585 real motor + propeller tests** with a link per row (`data/motor_tests.csv`: 3 to 30 inch, 205 motor + KV pairs) and the printed data of 241 motors
  (`data/motor_specs.csv`). When the pair you typed was tested, that test is used. 9 tests that contradict themselves are kept out (`data/motor_tests_to_check.csv`).
- **Otherwise `thrust.py` estimates the table** from those tests and says ESTIMATE in every report. Each real test was estimated without itself to see how far
  off this is: with other tests of the same motor, half are within 5% in thrust and power and nine of ten within 16%; for a motor that was never
  tested 8% and 6%, nine of ten within 22%.
- **Tested on data it has never seen**: `python thrust.py --compare` estimates 629 maker tests of 226 motors in `data/unseen_tests.csv` (FPV-DB, CC BY 4.0),
  which no estimate reads. Half are within 12% in full-throttle thrust, nine of ten within 38% (5 inch: 9% and 26%); an independent bench with 24 other
  motors gives 9% and 23%, and 4% and 11% in power. That is worse than the hidden-test numbers above, so the reports now state 10% / 35% for a new motor.
- **3D propellers**: no thrust test of one was found anywhere. PyThrust calculates how a symmetric blade differs from a normal one (0.71 x the thrust, 0.74 x the
  torque for the 513D). The only published numbers fit: 12.6 N maximum with this motor (estimate 12.5 N). A quadcopter with these propellers used 13 to 21% more
  power in hover than estimated, electronics included, so expect somewhat shorter flights.
- **ESC size**: full-throttle amps on a full battery, 20% to spare, rounded up to a size that is sold. A typed ESC still limits the thrust, and the report warns
  when it is too small.
- The table that was used is saved as `<prefix>_thrust_table.csv`, and inside `<prefix>_config_used.yaml`.
- `examples/my_drone.yaml`: 8 x LPD 2306.5 2000KV + Gemfan 513D. The automatic battery stays the Tattu 6S 7000 25C; the time before a search is 7.8 minutes
  (6.1 with the older hand-made table, which needed more power at high thrust).

Without `thrust_table: auto` every number is as in 3.9.1.

# opt.py 3.9.1: a much longer battery list (Jan 2027)

- **`data/battery_packs.csv` has 373 real packs from 24 brands instead of 70** (240 of them 6S). Every row has the page it was read from.
- **19 packs have measured values** (4 before) from the Rotorama Battery Benchmark: resistance, capacity, and the steady current that heats the pack by 35 K
  over a whole flight (new column `steady_a`). The check against overheating uses that current where it is known.
- New columns `price`, `currency`, `price_source` and `stock`; the report prints them for the chosen pack. They do not change the choice. 52 packs were
  in stock at a Korean shop when the list was made.
- **50 packs are kept out** in `data/battery_packs_to_check.csv`, mostly because their label promises more energy per kg than packs that were really weighed.
- Semi-solid packs are limited to 3C, also where the shop prints 5C or 10C continuous.
- Nine old rows carry the heavier of two weights printed by the maker.
- Choosing takes longer because there is more to try: about 75 seconds instead of 18 for `examples/auto_battery_5inch.yaml` (6S).

With that example the choice before the search is now 2 x Polytronics FX 2800 6S: 7.0 minutes on the best side, 1.39 x the weight at the worst angle. The old list
gave 1 x CNHL G+Plus 5000: 6.2 minutes, 1.48 x. Scores of a design with a typed battery do not change.

# opt.py 3.9: hover time on the drone's best side (Dec 2026)

A drone that can hover at any angle spends its time on the side that costs least. Up to 3.8 its hover time was the average of six sides.

- **`power.hover_attitude: best`** (the default): flight time, efficiency, the minimum flight time, the payload that must leave a
  hover time, the automatic battery and `parts.py` all use the cheapest side. `average` gives the old numbers.
- **Every direction is searched**, not only six (new file `attitude.py`). `tests/check_engine.py` compares it with 500 directions solved one by one.
- **Holding every angle stays a must-have**, with the spare thrust and the torque reserve. Only the watts that count changed.
- The report names the best side and gives the average, the worst side and upright too.
- Jobs with a tilt limit below 90 degrees are still timed upright. The report says so when leaning would be cheaper.
- The battery check after a run no longer rejects its own pack for a strength of 1.299 when 1.3 is needed.

What it does to 8 five-inch rotors that hold every angle (two quick searches, T-Motor V2207 test table, normal props): 7.7 minutes on the
best side, 4.9 averaged over all directions. Two rotors then do nearly all the lifting, at about 84% throttle, and the other six idle. The power of an idling
motor is not in the test table, so the real time is likely a bit shorter.

Scores change only for `efficiency`, `flight_time`, and jobs with a minimum flight time at 90 degrees of tilt or more.

# opt.py 3.8.1: audit fixes (Dec 2026)

- **Exact starting layouts can win.** The search used to add noise to every valid starting layout and lose the layout itself. The exact
  ones, and the result before the final refinement, now compete for the final result. `search.seed_fraction: 0` switches the
  starting layouts off. (Written in a local copy of 3.5, moved here with its checks: `tests/check_selection.py`.)
- **Semi-solid packs had the wrong current limit.** "10C" on the label is a burst of a few seconds; the maker's constant limit is 3C.
  A 12 Ah pack was asked for 48 A and may give 36 A. Flight times that were built on it were too long: 8 five-inch rotors held up to
  45 degrees of tilt get about 9.8 minutes, not 13.3.
- **New warnings** when power comes from typed efficiencies or from printed motor constants, with how far those were from the makers'
  thrust tests, and when hovering with the reported payload needs more watts than the pack gives.
- **Power away from the few directions the search looks at.** With a tilt limit below 90 degrees the flight time is for standing upright;
  the report now also gives the power while leaning at the limit (a 45 degree layout: 11.8 minutes upright, 4.6 leaning). At every
  angle the search tunes six directions; the report now adds the average over 60 (5.7 minutes became 5.2).
- The report names the battery's highest power and says which numbers do not check it. The automatic battery says whether its watts are
  for standing upright or an average over the body directions.

Scores of a given layout are the same as in 3.8 and 3.7. Not fixed, only reported: payload, side force, agility, contact force and
one-motor-out numbers still assume that the pack can feed them.

# opt.py 3.8: the battery and the hub from the motor data (Dec 2026)

New file `autosize.py`: with `battery.pack: auto` the battery is picked from 70 real packs (`data/battery_packs.csv`) for a
wanted hover time, and with `hub.size: auto` / `hub.mass: auto` the hub becomes the smallest box that holds the battery and
the electronics. Without these settings every number is the same as in 3.7.

- **Solved together.** For every pack: hub box, mass, max thrust on that pack when nearly empty, the heaviest weight held at
  the worst angle (opt.py's exact face test), hover power, minutes. The lightest pack that reaches the time wins.
- **Out of reach is said, not hidden.** The report then gives the longest flight, and the longest any amount of battery could
  give. The time is a must-have for the search only when a pack reaches it. If no pack is strong enough, the run stops.
- **Max thrust under a real load.** Up to 3.7 a computed max thrust means every motor at full throttle at once. No hover asks for that,
  and it calls for packs that are far too heavy. An automatic pack must feed the hardest hover job instead: `hover_check.weight_margin` x weight
  plus the torque reserve, at the worst angle (`battery.max_thrust_load`). A typed pack keeps the old rule.
- **`propulsion.thrust_table`**: the motor maker's test table instead of propeller data. The solver gives the table's watts and
  rpm back at every row.
- **Packs at their real places.** The packs and the electronics are boxes inside the hub, so the centre of mass and the
  inertia are right; the hub is shifted to put the centre of mass at the origin.
- **After a run** (and with `--evaluate`) the choice is repeated with the real layout; `battery.auto.layout_from` uses it.
- **Measured pack data**: resistance and steady current of race packs and Li-ion packs follow an independent bench, not the label.
- **`parts.py`**: `batteries: auto` lets every motor + propeller get its own pack.
- The cell count comes from `battery.auto.cells` or `propulsion.motor_rated_voltage`. It is never guessed.

## Check

`tests/check_autosize.py`: mass, watts, minutes and strength of the estimate are within 2% of opt.py's full scoring of the same
layout; the strength is within 1% of the weakest of 250 linear programs; all 70 packs fit in their hubs without touching.

## Limits

- The estimate before the search uses a typical layout. An 8-rotor layout found by a search needed 2.70 times the power of
  rotors that all point up; the typical one needs 2.74 times.
- Rotors of several types need a layout first (`battery.auto.layout_from`).
- Pack resistances are estimates except for four packs, and the pack list is a snapshot of the makers' pages (December 2026).

# opt.py 3.7: thrust lost in another rotor's air stream (Dec 2026)

Up to 3.6 a rotor kept its full thrust wherever it sat; the airflow rules only punished layouts whose streams hit other
parts within about 25 cm. Real propellers lose thrust in a stream, also farther away: one propeller 1 to 3 diameters
behind another gives about 45% less. New file `wash.py` estimates that loss, and every check that uses max thrust now
uses the lowered value: hover, one motor out, payload, side force, agility, contact force, tilt range, motor strength, the
mixer-table check and the thrust limits in the power numbers. The airflow rules of 3.6 stay as they are.

**Setting:** `wake.thrust_loss: off | low | middle | high` or a number. `middle` (1) is the default, `low` is 0.7 and
`high` 1.3 times the loss. `off` gives the numbers of 3.6 (`tests/legacy_v36.yaml`).

**Propeller pitch:** steep propellers lose less than flat ones. The pitch comes from the name in `propulsion.prop`; without
a name type `propeller.pitch` in metres, or the typical 0.7 x diameter is used and the report says so.

## How it works

1. The air behind a propeller is a round jet that slows down and widens with distance.
2. Its speed is averaged over the other propeller's disc, so partly covered discs and tilted axes count for their part.
   Any layout works; nothing assumes symmetry. Streams of several rotors add up.
3. The loss at that air speed is a fit to 1140 UIUC wind-tunnel runs with airspeed (4 to 11 inch propellers). Air blowing
   INTO a rotor's own stream (two rotors facing each other) costs up to 30%, also from tests.
4. Every rotor gets the worst loss it can see, with every other rotor at full thrust in its worst direction. That is on
   the safe side, and the hover check stays exact and fast.

## How good it is

| Test | Thrust left in the test | Model (`middle`) |
|---|---|---|
| 9.4 inch propellers, 1 / 3 / 11 diameters behind (used for tuning) | 0.55 / 0.55 / 0.85 | 0.56 / 0.56 / 0.84 |
| the same moved 1 diameter sideways, at 1 / 3 / 5 / 7.5 diameters: gain (used for tuning) | 1.84 / 1.77 / 1.51 / 1.26 x | 1.77 / 1.77 / 1.50 / 1.21 x |
| two small quadrotors above each other, 2.9 / more than 13.6 diameters (NOT used) | 0.65-0.70 / 0.95-0.98 | 0.56 / 0.88 (`low`: 0.69 / 0.92) |

So `middle` is probably somewhat pessimistic for small propellers. No test was found for tilted or crossing streams,
reversible rotors and ducted fans, and an omnidirectional drone has mostly those. The report names every rotor that loses
0.5% or more, whose stream it sits in, and says "ROUGH ESTIMATE" or "NOT COVERED" where the tests do not reach.
Not included: the extra power in moving air, blocking by the frame, fast flight, the ground.

## What it changes

Little for layouts that already pass the airflow rules, because those keep the streams away from the rotors. `--fast` runs
of the default drone, seeds 1 / 2 / 3:

| `wake.thrust_loss` | Net score | Time |
|---|---|---|
| `off` (= 3.6) | 1.141 / 1.179 / 1.286 | 28.0 / 28.0 / 29.3 s |
| `middle` | 1.251 / 1.206 / 1.223 | 29.5 / 28.9 / 27.0 s |

The score differences are run-to-run scatter, not an effect of the loss: any small change sends the search another way.
Scored again with the loss on, two of the three `off` designs keep their score and stay valid; the first one sat exactly
on the 30% margin, loses 1% on one rotor and just fails. One design takes about 6% longer to score (0.60 instead of
0.56 ms). In `--fast` runs of the four example drones no
rotor of the final design loses 0.5% or more.
Layouts with a rotor in a stream beyond 25 cm are the ones that change: among designs scattered around the starting
layouts, 63 of 400 lose more than 2% on some rotor, up to 38%.

## Files

- Results: `thrust_loss_in_streams`, `hover_safety_factor_without_stream_loss`, `thrust_loss_strength`; per rotor (also in
  the mount table) `thrust_min_in_stream_N` and `thrust_max_in_stream_N` next to the limits of the rotor on its own.
- `tests/check_wash.py`, and `tests/run_checks.py --same` also takes a 3.6 `opt.py` (every number must be the same).

# opt.py 3.6: fixes from the December review (22 Dec 2026)

Three reviews of 3.5 (physics, search and scoring, motor and battery) found errors in the code. This version fixes the
ones with a clear answer. **Some old designs score differently, and some are no longer valid.** Re-score yours with
`python opt.py --config my.yaml --evaluate my_results.json`; `tests/legacy_v35.yaml` brings back the old settings.

## What can make an old design fail or change

| Change | Effect on old designs |
|---|---|
| **CW and CCW were swapped** in every mount table, mixer table, URDF and plot. The maths was right, the names were wrong. A `+1` rotor turns CCW seen from the side it pushes towards (PX4: positive KM). | Layouts and scores are the same. Tables saved by 3.5 or earlier have the two names the wrong way round: make new ones with `--evaluate` before building. If ALL propellers of a drone were swapped, its yaw command would be reversed. |
| **30% spare thrust by default**: `hover_check.weight_margin` is 1.3, was 1.0. With 1.0 a drone whose motors are slightly weaker than planned already fails. | A design whose weakest direction holds less than 1.3 x its weight (with the steering reserve) is no longer valid. Configs that set `weight_margin` themselves keep their value. |
| **Battery cutoff voltage**: full throttle is now held where the pack stays above its cutoff (3.3 V per LiPo cell). 3.5 let it sag to 2.2 V in one example. | Less max thrust on small packs: 6S 1500 mAh with eight 5-inch rotors 7.7 N before, 4.5 N now. A measured `battery.cell_resistance` matters a lot here. |
| **End of the flight**: max thrust is worked out at `max_thrust_charge` or at the charge where the flight ends, whichever is lower. | With the default 80% usable charge: at 20% instead of 30%. |
| **Reverse thrust with propeller data** is `propulsion.reverse_thrust_ratio` (0.73) x the computed forward thrust. It used to stay at the typed number, even above the forward thrust. | Usually less reverse thrust, so less force in the weakest direction. The 0.73 is an estimate. |
| **Wake lengths grow with the main propeller** (`wake.reference_diameter`). The defaults belong to a 5-inch propeller and used to stay 25 cm for any size. Lengths you typed are not touched. | Layouts with big propellers and default wake lengths get stricter airflow rules. |
| **Minimum flight time** is charged to every design that misses it. It used to count only once all other rules passed, so a nearly legal design scored better than a legal one. | The search now really looks for legal designs. |
| **Side force** is taken at a right angle to the weight. The old formula added the two as if they could point the same way. | More side force reported (up to several times more for omnidirectional drones), and a `side_force_reserve` is easier to meet. |

## A better final refinement

`search.polish: both` is the new default: a refinement that follows the slope of a smoothed score (`smooth`), then
COBYLA, and the better result is kept. The score is always a "worst direction" number with sharp ridges, and COBYLA
alone got stuck on them. From the same 2 starting layouts per goal, the smooth step beat COBYLA for all 11 goals.
`--fast` runs, 3.5 against 3.6 (scores of single short runs, and 3.6 also had to keep the 30% margin):

| Drone | 3.5 | 3.6 |
|---|---|---|
| default, seeds 1 / 2 / 3 | 0.85 / 1.00 / 0.93 | 1.14 / 1.18 / 1.29 |
| `omni_offset_camera` (margin) | 1.56 | 1.78 |
| `mixed_lift_steer` (payload; the side-force fix helps too) | 0.95 | 1.39 |
| `heavy_lift_hex` (efficiency; margin 1.15) | 0.611 | 0.616 |
| `pythrust_hex13` (flight time) | 0.47 | 0.53 |

A config that says `polish: cobyla` keeps COBYLA. Copies of the old `drone_config.yaml` do say that: change it to `both`.

## Search and results

- Every run has a seed; it is printed and saved. `<prefix>_config_used.yaml` now holds the values from the command line
  too, so it repeats the search, with any number of workers. (Only the very first run after an update can differ,
  because the code is compiled during it.)
- The scores of all runs are printed and saved, with a warning when the best ones differ by more than 2%.
- No valid starting layout: the search starts from the random layouts that miss the rules by the least.
- Identical rotors: only the NUMBER of CCW rotors matters, because the search may put any rotor anywhere. The 70 balanced
  patterns of 8 rotors are one problem, so `num_spins` now goes 4/4, 5/3, 6/2. Differences between balanced patterns
  in earlier results were run-to-run scatter.
- `--evaluate`: a rotor outside its radius or tilt limits makes a design invalid; the best design is the best valid one;
  the mount and mixer tables are written too (`<prefix>_eval_mounts.csv`, `_eval_mixer.csv`).
- The mount and mixer tables have a `valid` column, and the report names the broken rules.
- An existing `<prefix>_results.json` is kept under its date and time instead of being overwritten.
- Settings out of range are refused with a message: negative penalties, sizes in the wrong unit, text instead of
  numbers, `yes`-like text for true/false, and more.

## New report lines

- How strong the motors must be for the job at the real weight, so how much weaker they may turn out.
- The hover strength when the flight controller uses the exported least-squares mixer table and nothing else. It is often
  below 1: the hover check assumes a controller that shares thrust again when a motor reaches its limit. Report only.
- Goal balance: how close the weakest direction is to the most any layout of that mass can have.

## Smaller fixes

- Gaps to the hub and other boxes get the same finer distance steps as gaps between rotors (3.5 understated some).
- Arm stiffness: the arm is clamped where it leaves the hub box, not at `arm.hub_radius` for every arm.
- `min_weight_factor` also counts in the motor-failure job. The payload for a flight time is solved exactly.
- A rotor type with its own typed diameter or max thrust no longer inherits the main rotor's named propeller and motor.
- Rotors without propeller data load the battery as well. A fixed-voltage pack gives no flight time above its current
  limit. Reversed rotors no longer get throttle and rpm from the forward curve. A warning when even hover is outside
  the propeller data, and when a battery is added to the default `hub.mass`, which already has one.
- `lookup.py`: `5x4.3x3` is a three-blade propeller, and data for another blade count comes last, with a clear warning.
  Battery labels: `10,000mAh`, `35-70C` and `60C/120C` (the lower rating counts), C rating and amperes together (the
  lower limit counts). `propulsion.motor_rated_voltage` for the resistance estimate.
- `parts.py`: the screen uses every hover direction, the reverse power factor and the same battery and ESC settings as
  the exact check (its estimates now match to about 0.1%); it goes on down the list until a combination is valid;
  `--rank goal` compares minutes, watts, metres and kilograms; one motor has one resistance whatever the battery; typed
  wake lengths follow the propeller; `--old-battery-mass` takes the old battery out of `hub.mass`.

## Left open on purpose

These need a decision or new physics, not a repair: wakes do not reduce thrust or cost power; wakes end after two
propeller diameters; the hover check does not demand that a simple mixer can do the job; the default goal, and one
wake-penalty weight for all goals; arm mass is not tied to the tube size, and brackets and arm twist are missing; one
total current limit instead of one per motor; the dead band of reversible motors near zero thrust.

## Checks

`python tests/run_checks.py` runs its parts side by side (about 4 minutes on 4 cores). New: `tests/check_search.py`
(search, refinement, repeatability, `--evaluate`, refused settings, spin directions) and brute-force checks of the new
side-force formula and report lines. `--same <3.5 opt.py>` scores the same designs with both versions and allows
differences only in the numbers corrected above, and only in the right direction. It replaces `--same34`.

# opt.py 3.5: parts by the names printed on them (15 Dec 2026)

Version 3.4 needed a propeller data file and a cell file. Version 3.5 takes what is written on the parts or in
the shop listing, finds the data itself, and says how good it is. Configs without the new keys give the same
numbers as 3.4.

## Propeller by name: `propulsion.prop: "APC 13x6.5E"`

`lookup.py` reads the maker, diameter x pitch (inches, or mm) and type letters, however they are written
("apc 13 x 6.5 thin electric" is the same), and looks in every source:

| Source | What it is | How it gets here |
|---|---|---|
| your own tables | thrust-stand or maker tables (CSV: rpm, thrust, torque, in any common units), or APC / UIUC files you have | a `prop_data/` folder next to the config, or `propulsion.prop_data_dir` |
| UIUC Propeller Data Site | wind-tunnel static tests (measured), 248 propellers of APC, Aeronaut, Graupner, GWS, Master Airscrew and others | index read once (4 pages); each test file (under 1 kB) fetched when needed |
| APC | APC's calculated performance for its 443 propellers | downloaded once (8 MB) |

All of it goes into `~/.drone_opt/data` (or `$DRONE_OPT_DATA`) and works offline afterwards. Not usable: eCalc
(paid, closed), IEEE DataPort motor datasets (subscription), and T-Motor / KDE / Tyto data as a database (PDF tables
or a login); type or export those into a CSV in `prop_data/` instead.

Which one is used (`prop_source: auto`): the same maker, size and type, your own test first, then a UIUC test, then
APC's calculation. If there is none: the same size of another type, then the nearest size of the same type
(diameter within 8 %, pitch within 25 %; its coefficients at the size you typed), then another maker's propeller of
the same size, each with a warning. If nothing is close, the run stops and lists the nearest propellers in the data.
`prop_strict: true` allows exact matches only; `prop_source` can also force `measured`, `calculated`, `apc`,
`uiuc`, `user` or one data id.

Every source that has the same propeller is compared at a speed they all cover, and the report says by how much
they differ:

    prop data: 'APC 13x6.5E' -> UIUC wind-tunnel test: APC 13x6.5E (volume 4, apce_13x65_static_0537od.txt)
    [measured], exact match.  Compared at 4260 rpm: APC 13x6.5E: thrust coeff -8.4%, power coeff +1.7%, hover power
    for the same thrust +16.0%.  Sources differ by up to 16%
    warning: the sources disagree by up to 16%: flight time and max thrust are uncertain by about that much

This matters: the example layout below passes its hover check with the UIUC test, and misses it (safety factor
0.99998) when scored with APC's calculated data for the same propeller, which predicts 7 % less max thrust. The
report also warns when full throttle runs above the fastest speed in the data. The diameter comes from the name.

`python lookup.py "APC 13x6.5E"` prints every match and the comparison without running the optimizer;
`--near 10` lists the nearest propellers of any maker.

## Battery by its label: `battery.pack: "6S 5000mAh 50C 750g"`

Cells (`6S`, `6S2P`), the pack's capacity, the C rating (or a max current in A), the weight (it goes into the hub
box) and LiPo (default), LiHV or Li-ion. It becomes a PyThrust cell model with a generic discharge curve and an
internal resistance estimated from the capacity (15 mOhm·Ah per LiPo cell, 60 for Li-ion; `battery.cell_resistance`
to give a measured one). The report lists what was assumed.

## Motors

`motor_resistance` and `motor_no_load_current` may be left out: they are estimated from `motor_max_current`
(15 % copper loss at max current, no-load current 2.5 % of it) and the report says so.

## parts.py

Catalog props can be names (`{prop: "APC 14x7E", mass: 0.036}`) and batteries labels
(`{pack: ["6S4P 16800mAh Li-ion 80A 1680g", "6S5P 21000mAh Li-ion 100A 2100g"]}`); motors need only Kv and max current.
On the example catalog (3 motors x 3 props x 3 packs) the best is 380 Kv + APC 14x7E + 6S5P: 50.9 min on the saved
layout.

## Data no longer shipped

`examples/data/` (one APC file and one UIUC file) is gone: APC's terms allow downloading for your own
non-commercial use but not passing the files on. Both are fetched on first use instead (`THIRD_PARTY_NOTICES.md`).
The example now names its propeller and battery; it hovers 43.5 min (3.4: 37.5 min, with APC's data and the sample
cell file).

## Checks

`tests/check_lookup.py` (18 checks, in `run_checks.py`): names in different spellings; APC by name = the APC file
point for point and the same derived numbers; UIUC by name = the test file's rows, including file names that drop
the decimal point; your own table in g and N m gives back its CT and CP; a table with only electrical power is
refused; the fallback order; the reported differences = the sources' coefficients; label energy = PyThrust's
integral; label weight into the hub; motor estimates. `run_checks.py --same34 <3.4 opt.py>`: a case that names its
propeller gives exactly the numbers 3.4 gives with that data file (difference 0).

# opt.py 3.4: real motor, propeller and battery data with PyThrust (15 Dec 2026)

Until 3.3 every rotor was described by typed numbers: max thrust, drag torque per newton (`c_tau`), figure of merit
and motor efficiency (constant), and the battery by its Wh. Version 3.4 can work these out from real parts with
[PyThrust](https://github.com/Setuav/PyThrust) 0.7.0 (Apache-2.0, copied unchanged into `pythrust/`; see
`THIRD_PARTY_NOTICES.md`). Without the new sections, every number is the same as in 3.3 (checked: 10 configs x 200
designs, every number including the report-only ones, difference exactly 0).

## What PyThrust now decides (new `propulsion` section, per rotor type too)

Give a propeller data file (APC `PER3_*.dat` or a UIUC static test) and the motor's Kv, winding resistance and
no-load current (or a QPROP motor file), plus current limits. `propulsion.py` then computes, once when the config
is loaded (the search itself never calls PyThrust, so it is as fast as before):

| Number | How | Replaces |
|---|---|---|
| Max thrust | every motor at full throttle at once, the battery at `battery.max_thrust_charge` (30 %) and sagging under the total current; each motor held to its own, its ESC's and the pack's current limit (the report says which limit binds) | `motor.max_thrust_forward` |
| `c_tau` | least-squares torque/thrust over 8-100 % of max thrust | `propeller.drag_torque_coeff` |
| Hover power | battery-side power fitted as `P = c0 + k T^p` (c0 = no-load losses; momentum theory is c0 = 0, p = 1.5); the thrust-split solver now minimizes this curve | `figure_of_merit`, `motor.efficiency` |
| Response time | small-signal time constant `J / (Kt^2/R + dQ/domega)` at the hover thrust; J = prop + motor rotor inertia | `motor.time_constant` (report, URDF) |

The report adds, for the upright hover split, each rotor's throttle, rpm and current against its limit, and the
battery current and C-rate. `<prefix>_propulsion.json` keeps every PyThrust number.

Why it matters: on the example below, max thrust is limited by the pack (20 A cells x 4 in parallel = 80 A) to
16.2 N per rotor, not by the motors; a typed 15 or 25 N would have been wrong in either direction. Typed `c_tau`
defaults (0.02 m for a 5-inch prop) are about twice what typical Ct/Cp give, which overstates yaw authority.

## Battery (new `battery` section)

`cell_file` (PyThrust's cell curves: open-circuit voltage and resistance against depth of discharge; `example` = its
sample 4.2 Ah Li-ion cell) x `series` x `parallel`, or a fixed `voltage`. Flight time comes from discharging the pack
at constant power until `power.usable_fraction`, the cutoff voltage or the current limit, tabulated against power
(checked against direct integration within 1 %). `mass` / `cell_mass` go into the hub box, so a bigger pack is
heavier in the search. Ageing: `resistance_factor`, `capacity_factor`.

## Goals

- `flight_time` (new): hover minutes on the battery / minutes of the ideal arm-free straight-up drone.
- `payload` with `requirements.min_flight_time_min`: the payload must also leave that hover time (the payload's
  weight and the moment it makes are both in the power split).
- `efficiency`, `margin`, `agility`, `fault_tolerance`, `side_force`, `contact_force` use the PyThrust thrust limits
  and `c_tau` automatically.

## Parts finder (`parts.py`, new)

The other way round: for a design opt.py found, every combination of the motors, props and batteries in a catalog
file is screened with PyThrust (enough max thrust for the design at the new mass, estimated hover time), the best
`--check` are re-scored exactly by opt.py (`--evaluate`, every rule), and with `--search K` the best K get a new
layout, repeated for `--rounds` until the winner stays. Output: `<prefix>_parts/parts_ranking.csv` and one
ready-to-run config per combination. On the example catalog (3 motors x 2 props x 4 batteries = 24): 6 pass the
screen, 2 of the best 4 pass the exact check, and a new layout for the winner (520 Kv, APC 13x6.5E, 6S5P) hovers
39.4 min vs 37.5 min for the original parts.

## Other changes

- `--evaluate` also writes `<prefix>_eval_results.json`. Results JSON: `battery_mass_kg`, `rotor_mass_kg` per rotor,
  `upright_hover_operating_points`.
- `legacy_v1/` removed (it is in the git history); `.gitattributes` marks plot HTML files as generated and
  `pythrust/` as vendored, so GitHub counts the repo as Python.
- New example `examples/pythrust_hex13.yaml` (APC 13x6.5E, 440 Kv, 6S4P Li-ion; flight_time goal; 37.5 min with
  a 1.1 x thrust margin) and `examples/parts_catalog_example.yaml`.

## Checks

`python tests/run_checks.py --same <v3.3 opt.py>`: all pass (7 minutes). Engine checks on 9 cases, propulsion checks, report consistency on 10 cases (400 designs each), and identical numbers to 3.3 on 10 configs x 200 designs.

- New case `tests/cases/J_pythrust_hex13.json`: every engine check (LP ray shooting, hover power against a general
  convex solver, compiled power solver against SLSQP) runs with PyThrust's curved power law and limits.
- New `tests/check_propulsion.py`: fitted power curve vs PyThrust at thrusts not used for the fit (max 1.3 %);
  full-throttle currents within every limit and bus voltage = OCV - R I; torque/thrust within 5 % of `c_tau`
  (30-90 % thrust; opt.py's drag torque is linear, the real one drifts about 4 %); time constant vs a simulated 1 %
  voltage step (71.9 ms vs 71.8 ms); flight-time table vs direct integration (< 1 %); reference power vs a general
  solver; flight-limited payload meets the hover time and fails with 2 % more.
- `--same`: version 3.3 and 3.4 score every case and example identically when no propulsion data is given.

## Limits

- PyThrust is a steady-state, isolated-rotor model: no rotor-rotor or rotor-frame aerodynamic interference in the
  power (the wake rules still penalize those layouts), no forward flight in opt.py.
- Reverse thrust and the idle thrust of one-way motors stay typed.
- The UIUC sample file and the `example` cell are test data: use your own prop file and cell curves for real
  numbers.

# opt.py 3.3: four new goals (10 Dec 2026)

Version 3.3 adds four values for `goal.objective`. Each is an exact test on the faces of the reachable-wrench
shape, like the hover check, so none of them is sampled. With the goals that already existed, 3.3 scores designs
exactly as 3.2 does: 11 configs (the 8 test cases and the 3 examples) x 120 designs gave the same pass/fail
decisions and every number with a difference of 0.

| Goal | What it maximizes | Score (`goal_value`) | Settings |
|---|---|---|---|
| `fault_tolerance` | worst hover safety factor with any one motor stopped (the one-motor-out table, which until now was only a pass/fail rule) | that factor (>= 1 = still does the job) | `requirements.motor_failure` (cap, torque share, margin); needs >= 7 rotors |
| `agility` | angular acceleration available about every axis while hovering at every allowed attitude; it replaces the torque reserve, the side-force reserve is kept; counts inertia (torque = J alpha) | rad/s^2 x `control.scaling_length` / g | none |
| `contact_force` | force a tool at `goal.contact_point` can press along `goal.contact_direction` while hovering with all reserves, including the twist from the tool's lever | force / weight | `goal.contact_point`, `goal.contact_direction` (new) |
| `tilt_range` | upright drones: largest tilt from upright at which the whole hover job still fits (bisection, 30 steps) | tilt / 90 deg | needs `hover_check.attitude_cap_deg` < 180 |

Every report and results JSON now also lists the angular acceleration, the contact force at `goal.contact_point`
and, for upright drones, the tilt range (`angular_accel_rad_s2`, `contact_force_N`, `tilt_range_deg`). A design that
fails its hover job reports 0 or less for the first two, like payload and side force.

Rule-breaking designs are pulled toward the same number (fault tolerance, agility, contact force), and toward
the weakest-direction force for `tilt_range`.

## Checks

`python tests/run_checks.py`: all pass. New checks on all 8 test cases:

| Check | Result |
|---|---|
| agility = LP ray shooting (rotor thrust limits, every face's worst point plus random points) | max rel. error 5e-15 |
| contact force at `goal.contact_point` = LP ray shooting | max rel. error 2e-13 |
| contact force at an off-centre tool point (0.25, 0.05, -0.10) m = LP ray shooting | max rel. error 7e-13 |
| tilt range: the job fits just inside it and fails just outside (5 upright cases, 24 designs) | pass |
| reports: failing designs show no agility, contact force or full tilt range; passing ones reach the required tilt | pass on all 9 configs |

The one-motor-out factors were already checked against LPs.

## Short trial runs

One run each, `--fast --seed 1` (at most 100 generations), so the numbers show direction, not final results.
Reference: the same run with the old goal.

| Drone | Goal | New goal's number | What it cost (other numbers of the same design) |
|---|---|---|---|
| default 8-rotor | fault_tolerance | worst one-motor-out factor 0.68 -> 0.77 | balance 0.98 -> 0.76; mean hover power 838 -> 901 W |
| default 8-rotor | agility | 111 -> 137 rad/s^2 | balance 0.98 -> 0.71; worst one-motor-out factor 0.68 -> 0.57 |
| default 8-rotor, tool 0.30 m ahead pressing along +x | contact_force | 14.5 -> 39.2 N (0.78 -> 2.10 x weight) | weakest-direction force 1.47 -> 1.08 x weight; agility 111 -> 45 rad/s^2 |
| mixed lift + steer (reference: payload goal) | tilt_range | 40.7 -> 40.7 deg | payload 1.14 -> 0.90 x mass. No gain: the sideways thrust of the 4 small steering rotors sets the limit |
| same, lift rotors allowed 45 deg tilt instead of 25 | tilt_range | 38.1 -> 41.6 deg | payload 1.35 -> 1.14 x mass; same hover power (532 W) |

## Time per design

| Config | Old goal | New goal |
|---|---|---|
| default 8-rotor | balance 0.79 ms | fault_tolerance 1.44 ms (the one-motor-out table); agility 0.75 ms; contact_force 0.78 ms |
| mixed lift + steer | balance 0.66 ms | tilt_range 1.11 ms; contact_force 0.73 ms |

## Not added (see the proposal)

Flight time ranks designs exactly like `efficiency` with a fixed battery; total mass and arm stiffness change only
with arm length, like `compact`; cost is fixed by the rotors in the config; noise has no tip-speed model. Holding
one goal at a floor while maximizing another (`requirements.min_<goal>` and a sweep script) is the next step.

---

# opt.py 3.2: fixes from the December 2026 code review, merged into 3.1

On 7 Dec 2026 a code review was run on `opt.py` **3.0**, and the fixes were applied to a 3.0 copy (the
`drone_opt_v3` folder). Version 3.1 (15 Nov 2026) already had some of them. Version 3.2 is 3.1 plus the fixes
that 3.1 did not have yet. It has no new settings, and the default drone gets the same scores as before.

| Fix | Already in 3.1? | In 3.2 |
|---|---|---|
| Hover power only at attitudes the job allows: with a cap of 90-179 deg the upside-down attitude is no longer used, and a tilted `up_axis` gives 5 directions instead of 7 | no | yes. Cap 120 deg: 5 directions (3.1: 6, including upside-down). Default drone: the same 6 directions in the same order |
| Arms checked against components from where they leave the hub box, not from `arm.hub_radius` | no | yes. A sensor box next to the hub that an arm went through: 3.1 reported a 3 mm gap, 3.2 reports 17 mm of overlap |
| Side force also checked at the lighter weight (`min_weight_factor`) | yes | 3.1 version kept |
| Power split: no jump at T = 0 | yes | 3.1 version kept |
| CW/CCW balance within each rotor type (mixed layouts) | no | yes. Mixed lift + steer example: `++++----` (all lift rotors one way) is replaced by `+--++--+` |
| Wider search bounds for the two periodic angles (+-2 pi), wrapped back to +-pi at the end | no | yes. Start population and seeds still use +-pi |
| Refinement of several runs in parallel on the worker pool | no | yes, for the 3.1 refinement (`search.polish`: COBYLA by default, or Powell). The 3.0 copy ran Powell in parallel, which 3.1 had found never improves a result |
| Plot: arms drawn to the motor, not the rotor centre; thrust cones at the prop | no | yes |
| `--evaluate` with `--plot` writes a 3D view of each saved design | no | yes |
| Report labels say which reference the efficiency and power ratios use | no | yes |
| Rotor count checked before the spin patterns are built | no | yes |

**Checks** (`python tests/run_checks.py --old <v3.0 opt.py>`): all 102 pass. Every legacy case reproduces
v3.0 to about 1e-13 with `tests/legacy_v30.yaml`, except the off-centre camera example, where the new arm check
changes `overlap_penalty` by up to 0.12% (pass/fail decisions identical on all 300 designs; with the old arm check
it matches to 7e-14). The runner now lists that difference as expected. A short run with 2 runs in parallel
(15 generations) refined both results with COBYLA (0.646 -> 0.714, 0.720 -> 0.816).

---

# opt.py 3.1: what changed after the two code reviews

Two reviews suggested about 30 fixes and improvements. Each one was tested on the code before anything
was changed. This file lists the verdicts with the evidence. All numbers come from the model and from
short trial runs (one run, at most 100 generations); none are from flight tests.

## Summary

| | Version 3.0 | Version 3.1 |
|---|---|---|
| Time to score one design (8 / 10 rotors, omnidirectional) | 2.09 / 3.93 ms | 0.68 / 1.05 ms (3.1x / 3.7x faster) |
| Time to score one design (mixed lift + steer / heavy-lift hex) | 2.00 / 0.87 ms | 1.15 / 0.55 ms (1.7x / 1.6x faster) |
| Local refinement after the search | Powell: ended on an invalid design in 8 of 8 test runs, so it was discarded | COBYLA: improved all 8 (see below) |
| Inconsistent reports (failed job shown with payload > 0 or safety factor >= 1) | up to 102 of 500 designs in one-way-motor tests | 0 |
| Clearance estimate for tilted parts | 4-axis test: understates gaps by up to 19 mm | 4 axes + closest-point refinement: within 0.1 mm, still a safe lower bound |
| Exports | results, mount table | + mixer table, URDF simulator model, inertia tensor |

With the settings in `tests/legacy_v30.yaml`, version 3.1 scores designs like 3.0 and 2.0: the same
pass/fail decision on all test designs (2,400 against v3.0, 1,800 against v2), numbers equal to about 1e-13 (`python tests/run_checks.py --old ...`).

## Refinement: Powell vs COBYLA (same search result, only the refinement differs)

| Goal | Search result | Powell | COBYLA |
|---|---|---|---|
| balance (seed 1 / 2) | 0.854 / 0.822 | no change (invalid end, discarded) | 0.981 / 0.940 (+15% / +14%) |
| margin (seed 1 / 2) | 1.666 / 1.647 | no change | 1.762 / 1.683 (+6% / +2%) |
| payload, mixed lift + steer (seed 1 / 2) | 0.757 / 0.859 | no change | 0.986 / 0.975 (+30% / +13%) |
| compact (seed 1 / 2): farthest prop tip | 281 / 277 mm | no change | 267 / 265 mm |

Why Powell failed: with bounds, SciPy's Powell searches each direction over the whole allowed range. The
score has a cliff at the edge of the valid region (invalid designs score 100+), so the line search usually
settles on the invalid side, and Powell accepts that step even when it is worse. COBYLA is given each rule
separately and moves along their edges. These were short runs; after full-length searches the gain will
be smaller.

## Review 1

| Point | Verdict | What changed | Evidence |
|---|---|---|---|
| Bug 1: kink at T = 0 in the power solver | Real but tiny (about 0.0003 W) | Fixed in the fallback solver. The new default is a compiled barrier-Newton solver | Same power as SLSQP (largest difference 5e-11), 4-5x faster (75-170 us vs 340-850 us; the review claimed 100x) |
| Bug 2: payload reported for designs that fail at the lighter weight | Real | A design that fails its job reports 0 payload and no side force. Side force now also checks the lighter weight | v3.0 did this for 31 and 39 of 500 designs in two one-way-motor tests; v3.1: 0 |
| Bug 3: factor >= 1 while the requirement fails | Real, though in tests it showed in the main hover safety factor, not the motor-out table | A failed job always reports a factor below 1, in both places | v3.0: 26 and 102 of 500 designs in one-way tests; v3.1: 0 |
| Bug 4: cube twist only with extra boxes | Not a bug | Every second starting layout is now turned, for variety | Turned cubes gave the same best and mean starting score (0.660 / 0.597) and 4-5% fewer valid starts |
| Bug 5: rotors as point masses in the inertia | Real but small simplification | New option `control.rotor_inertia: solid`; the default stays `point` so the poster numbers do not move | Default drone: +1.7% inertia, -1.3% balance score; 10-inch mixed drone: +0.4-0.9% / -0.4% |
| A: compile the face directions | Right (0.35 of 2.2 ms per design) | Compiled elimination replaces 56 small SVDs | 346 -> 34 us; same safety factors to 1e-11 |
| A: skip the capability test for very bad designs | Not adopted | The test is now cheap, and skipping it would remove the guidance toward valid designs | |
| A: compiled hover-power solver | Adopted | See Bug 1 | |
| B: two extra SAT axes | Tested; they barely help | Did a stronger fix instead: parts that look closer than the rule get 12 closest-point steps, and the direction between the closest points is tested as one more axis | Wrongly "closer than 10 mm": 4 axes 6.0%, 6 axes 6.5%, refined 0.0% (prop-prop); arm-prop 9.2% -> 0.0%; never above the true gap |
| B: arm bending and natural frequency | Adopted | Every report gives the lowest arm frequency, tip deflection and axis tilt at full thrust. Optional minimum: `requirements.min_arm_frequency_hz` | Default drone: 44-48 Hz, 1.6-1.9 mm. Heavy-lift hex example: 28 Hz with an assumed 1 mm wall, which is low |
| B: motor bandwidth (time constants) | Not adopted yet | Needs a slew-rate model in which holding the weight and steering share each motor's range. A simple column scaling would give misleading numbers | Next step |
| C: symmetry option (5N -> 5N/2 variables) | Good idea, not done yet | | Next step: easier to build, faster search |
| C: COBYLA refinement | Adopted, now the default | `search.polish: cobyla` (or `powell`, or `false`) | Table above |

## Review 2

| Point | Verdict | What changed | Evidence |
|---|---|---|---|
| 1. Balance score treats a 10 N and a 35 N rotor alike | Right | The balance score and kappa weigh each rotor by its thrust range (`control.thrust_weighted_balance`) | No effect with identical rotors |
| 2. Invalid designs are pulled toward balance whatever the goal | Right | They are pulled toward a cheap version of the chosen goal (`penalties.goal_aware_guidance`) | Unchanged for goal balance |
| 3. Free use of the constraint tolerance | Right | A valid design that still overlaps by less than the tolerance pays the same rate as an invalid one (`penalties.tolerance_band`) | |
| 4. The wake penalty weighs differently against different goals | True, but no right exchange rate exists | Not changed. The report now says what share of the goal score the wake penalty takes; the weights are `wake.weight_hardware` and `weight_stream` | |
| 5. Smooth min/max (soft-min) | Not adopted | The population search does not need smoothness. COBYLA handles min/max well, and smoothing would make the optimized number differ from the reported exact one | |
| 6. Count only one wake per rotor, weighted by duty cycle | Not adopted | An omnidirectional drone runs every rotor both ways at some attitude, so both wakes matter. A duty-cycle weighting for upright drones needs a flight profile | |
| Part 2: 4- and 5-rotor drones | Not done | A different model: such drones tilt to move, so "hover at an angle" does not exist for them | Next step if you need it |
| Part 2: shared arms, coaxial pairs, arms to the hub surface | Not done | | |
| Part 2: search spin and rotor-type placement inside DE | Not needed | Rotor order does not matter because every rotor moves freely. Spin patterns are searched in the outer loop (`spin_patterns: all`) | |
| Part 2: frame drag in wind | Not done | `side_force_reserve` covers wind: 0.5 x rho x v^2 x Cd x A | |
| Part 2: flight-controller and simulator export | Adopted (mixer + URDF) | `<prefix>_mixer.csv`: each rotor's force and torque per newton and its row of the allocation matrix. `<prefix>_best.urdf`: mass, inertia, hub, boxes, arms, one joint per rotor with z along the thrust axis. PX4/ArduPilot-specific files and a printable hub are not done | URDF frames match the design to 1e-8 and a standard URDF parser loads it |

## Behaviour changes to know about

- The default refinement is COBYLA. `polish: true` in an old config now means COBYLA; use `polish: powell` for the old one.
- The tighter clearance estimate is correct and cheap, but in all 8 test runs the 10 mm gap rule was not
  the limiting rule. The airflow rules keep parts 18-48 mm apart, and compact designs are limited by the
  hover job. So it changed no result here; it matters when parts sit close, for example with ducts or
  relaxed wake rules.
- A design that fails its job now reports a safety factor below 1, no payload and no side force.
- With `min_weight_factor` below 1, side force is the smallest over the whole weight range.
- New files per run: `_mixer.csv` and `_best.urdf`. New report lines: arm stiffness, wake share of the score.

## Checks (`python tests/run_checks.py --old <earlier opt.py>`)

104 checks, all passing:
- LP brute force on 8 configurations: the existing checks, plus compiled faces = SVD faces, Newton power
  = SLSQP power, and refined clearance never above the true gap.
- Report consistency on 9 configurations.
- Reproduction of v3.0 (8 cases) and v2 (6 cases) with `tests/legacy_v30.yaml`.
