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

## Propeller data in examples/data/

- `PER3_13x65E.dat`: APC's published performance data for the 13x6.5E propeller (APC Propellers), as included in
  PyThrust's test data.
- `apce_10x5_static_pg0819.txt`: a static test of an APC 10x5E propeller from the UIUC Propeller Data Site
  (University of Illinois, https://m-selig.ae.illinois.edu/props/propDB.html), as included in PyThrust's test data.
