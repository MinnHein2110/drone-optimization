# Third-party code and data

## PyThrust

`pythrust/` is a copy of [PyThrust](https://github.com/Setuav/PyThrust) version 0.7.0
(commit 2cf072e0457d9824e4ba0797fa828ce1e2243ae0), an electric propulsion analysis framework by Setuav
(author: Hüseyin Karakaya), licensed under the Apache License, Version 2.0. Its license is in
`pythrust/LICENSE`. The files are unchanged. PyThrust has no NOTICE file.

    Copyright (c) 2026 Setuav.
    Licensed under the Apache License, Version 2.0 (the "License"); you may not use these files except in
    compliance with the License. You may obtain a copy of the License at
    http://www.apache.org/licenses/LICENSE-2.0
    Unless required by applicable law or agreed to in writing, software distributed under the License is
    distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

PyThrust's motor model follows Mark Drela's QPROP formulation (MIT). `propulsion.py` in this repository is new
code that calls PyThrust; it is not part of PyThrust.

## Propeller data (downloaded, not included)

This repository ships no propeller data. `lookup.py` downloads it, on first use, into the user's own data folder
(`~/.drone_opt/data` or `$DRONE_OPT_DATA`):

- APC propeller performance files (`PER3_*.dat`), from https://www.apcprop.com/technical-information/file-downloads/
  (Landing Products, Inc.). APC's site terms allow viewing and downloading for your own non-commercial use and do
  not allow reproduction or distribution, which is why the files are not part of this repository. Do not commit or
  pass on the downloaded files.
- UIUC Propeller Data Site (University of Illinois at Urbana-Champaign, Applied Aerodynamics Group,
  https://m-selig.ae.illinois.edu/props/propDB.html): the volume index pages and individual static test files.
  Please cite it as the site asks if you publish results that use it, e.g. Brandt, J.B., Deters, R.W., Ananda,
  G.K., Dantsker, O.D. and Selig, M.S., UIUC Propeller Database, Vols 1-4, University of Illinois at
  Urbana-Champaign, Department of Aerospace Engineering, retrieved from https://m-selig.ae.illinois.edu/props/propDB.html.

Earlier versions (3.4) included one APC file (`PER3_13x65E.dat`) and one UIUC file in `examples/data/`; they were
removed in 3.5 and remain only in the git history.

## Motor tests (`data/motor_tests.csv`, `data/motor_specs.csv`, `data/motor_tests_to_check.csv`, `data/reverse_tests.csv`)

Measured numbers typed over from public pages on 1 and 2 Jan 2027, with the page in the `source` column of every row. No pictures, texts or files were
copied. The measurements belong to those who made them; credit them if you publish results that use them:

- Mini Quad Test Bench, Ryan Harrell, https://www.miniquadtestbench.com (222 tests, a part of that site; Copyright 2015 Ryan Harrell, no reuse
  licence is stated there). An independent bench.
- The makers' own tables: T-Motor / T-Hobby (ligpower.com), SunnySky, KDE Direct, Hobbywing; and BrotherHobby, EMAX, iFlight, RCINPower,
  Axisflying and GEPRC from manuals and listings at rotorama.com, thingbits.in and rcdrone.top.
- Cobra motors: propeller data sheets of Innov8tive Designs (innov8tivedesigns.com); Scorpion motors: data charts of scorpionsystem.com.
- BrotherHobby LPD 2306.5: the maker's table as shown by racedayquads.com. Further makers' manuals at rotorama.com.
- Reverse thrust: figures in arXiv 2605.24301 and arXiv 2103.16632.

## StrawsonDesign motor_propeller_testing (parts of `data/motor_tests.csv`)

From https://github.com/StrawsonDesign/motor_propeller_testing by PengCheng Cao and James Strawson, MIT licence, Copyright (c) 2018: 119 tests (note "bench: StrawsonDesign ..."),
taken from the raw logs, other columns and units, rows at the supply's current limit left out. The MIT licence text:

> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software
> without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
> persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright notice and this permission notice shall be included in all copies or
> substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
> MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
> WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## FPV-DB (parts of `data/motor_tests.csv` and `data/motor_specs.csv`)

From "FPV-DB: open dataset of FPV drone component specifications", https://fpv-db.com, https://github.com/fpvdb/fpv-db-data, DOI 10.5281/zenodo.23613812,
export of 1 Jan 2027, licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Changes: only motor tests, other columns, propeller sizes decoded from
their names, some motor names spelled as in `data/motor_tests.csv`, and repeated, incomplete or impossible tests left out. Used in
`data/motor_tests.csv` (628 tests, "fpv-db.com" in the note column) and in `data/motor_specs.csv` (144 motors, see its first lines). `data/thrust_model.json` is
calculated from the last two.

## Published measurements behind `wash.py` (numbers only, no data files or code copied)

- Shape of the thrust loss in moving air: fitted to 1140 runs with airspeed from the UIUC Propeller Data Site (above).
  Only the fitted numbers are in the code.
- One propeller behind another: Aerospace 2024, 11(11), 865, https://doi.org/10.3390/aerospace11110865 (CC BY 4.0).
- Propellers descending into their own stream: Flow 2023, 3, E7, https://doi.org/10.1017/flo.2022.31 (CC BY 4.0).
- Comparison only: one quadrotor above another, https://arxiv.org/abs/2507.09463.
