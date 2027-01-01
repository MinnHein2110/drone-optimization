"""
Checks of the version 3.5 lookups (lookup.py, and how propulsion.py / opt.py use them).

  1. names: maker, size and type letters are read the same however they are written
  2. APC by name = the APC file itself (same table, same derived numbers as giving prop_file)
  3. UIUC by name = the test file's rows (CT, CP at a tested speed), and decimals that the file names drop
  4. your own table: thrust (g) and torque (N m) at known rpm give back the CT and CP they were made from
  5. the ladder: exact > other type > nearest size (rescaled) > other maker > stop with the nearest listed
  6. comparison: the reported differences = the sources' coefficients at the reported speed
  7. battery label: energy = PyThrust's integral of the pack, current limit = C x Ah, weight to the hub
  8. motor estimates: 15 % copper loss at max current, no-load current 2.5 % of max; PyThrust solves with them

Needs the APC and UIUC indexes (downloaded on first use into ~/.drone_opt/data or $DRONE_OPT_DATA).
"""
import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import warnings
warnings.filterwarnings("ignore")
import numpy as np

import lookup as lk            # noqa: E402
import propulsion as pr        # noqa: E402

fails = 0


def check(name, cond, detail=""):
    global fails
    fails += (not cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name} {detail}")


# 1. names ---------------------------------------------------------------------------------------------------------
cases = {
    "APC 13x6.5E": ("APC", 13.0, 6.5, "E"),
    "apc 13 x 6.5 thin electric": ("APC", 13.0, 6.5, "E"),
    "APC 10x4.5 MR": ("APC", 10.0, 4.5, "MR"),
    "APC 9x6-4": ("APC", 9.0, 6.0, "-4"),
    "APC 9x6 3 blade": ("APC", 9.0, 6.0, "-3"),
    "T-Motor 15x5 CF": ("T-Motor", 15.0, 5.0, "CF"),
    "13x6.5": (None, 13.0, 6.5, None),
    "330 x 165 mm": (None, 330 / 25.4, 165 / 25.4, None),
}
bad = []
for text, want in cases.items():
    s = lk.PropSpec(text)
    got = (s.brand, s.diameter_in, s.pitch_in, s.series)
    if not (got[0] == want[0] and abs(got[1] - want[1]) < 1e-9 and abs(got[2] - want[2]) < 1e-9 and got[3] == want[3]):
        bad.append((text, got))
check("names are read the same however they are written", not bad, f"({len(cases)} spellings{'; ' + str(bad) if bad else ''})")
try:
    lk.PropSpec("APC thirteen inch")
    check("a name without a size is refused", False)
except ValueError:
    check("a name without a size is refused", True)

# 2. APC by name = the file ----------------------------------------------------------------------------------------
apc = lk.ApcSource()
entry = next(e for e in apc.entries() if e["id"] == "apc:13x6.5E")
path = apc.file(entry)
tab_file = pr.load_propeller(path, 0.3302)
tab_name, info = lk.find_prop("APC 13x6.5E", source="calculated")
same = (tab_file.diameter_m == tab_name.diameter_m and tab_file.rpm_levels == tab_name.rpm_levels
        and all([(q.j, q.ct, q.cp) for q in tab_file.data_by_rpm[r]] == [(q.j, q.ct, q.cp) for q in tab_name.data_by_rpm[r]]
                for r in tab_file.rpm_levels))
check("APC 13x6.5E by name (calculated) = APC's file, point for point", same, f"({len(tab_file.rpm_levels)} speeds)")
types = dict(base=dict(D_prop=0.3302, m_prop=0.03, m_motor=0.12, D_motor=0.045,
                       propulsion=dict(motor_kv=440, motor_resistance=0.12, motor_no_load_current=0.5,
                                       motor_max_current=30, esc_resistance=0.01, esc_max_current=30)))
bat = dict(cell_file="example", series=6, parallel=4, max_thrust_charge=0.3)
pw = dict(usable_fraction=0.85, battery_wh=0.0)
t_file = dict(types["base"], propulsion=dict(types["base"]["propulsion"], prop_file=path))
t_name = dict(types["base"], propulsion=dict(types["base"]["propulsion"], prop="APC 13x6.5E", prop_source="calculated"))
d_file = pr.derive(dict(base=t_file), dict(base=6), bat, pw, 1.225, 40.0)["types"]["base"]
d_name = pr.derive(dict(base=t_name), dict(base=6), bat, pw, 1.225, 40.0)["types"]["base"]
keys = ("T_fwd", "c_tau", "k_pow", "p_pow", "c0_pow", "time_constant")
check("derived max thrust, c_tau, power curve, time constant: name = file", all(d_file[k] == d_name[k] for k in keys),
      f"(T_fwd {d_name['T_fwd']:.3f} N)")

# 3. UIUC ------------------------------------------------------------------------------------------------------------
uiuc = lk.UiucSource()
ue = {e["file"]: e for e in uiuc.entries()}
e13 = ue["apce_13x65_static_0537od.txt"]
e125 = ue["ancf_125x75_static_0914od.txt"]
check("UIUC file names without decimal points: apce_13x65 = 13 x 6.5, ancf_125x75 = 12.5 x 7.5",
      (e13["D_in"], e13["P_in"], e125["D_in"], e125["P_in"]) == (13.0, 6.5, 12.5, 7.5))
with open(uiuc.file(e13)) as fh:
    rows = [list(map(float, ln.split())) for ln in fh.read().splitlines()[1:] if ln.strip()]
tab, info = lk.find_prop("APC 13x6.5E")
err = max(max(abs(lk.static_coeffs(tab, r)[0] - ct), abs(lk.static_coeffs(tab, r)[1] - cp)) for r, ct, cp in rows)
check("APC 13x6.5E by name (auto) = the UIUC test (measured beats calculated); CT, CP at every tested speed",
      info["chosen"]["id"] == "uiuc:apce_13x65_static_0537od" and err < 1e-12, f"({len(rows)} speeds, max diff {err:.1e})")

# 4. your own table -------------------------------------------------------------------------------------------------
rho, D = 1.20, 15 * lk.INCH
truth = [(3000.0, 0.070, 0.030), (4500.0, 0.072, 0.031), (6000.0, 0.073, 0.032), (7500.0, 0.074, 0.033)]
with tempfile.TemporaryDirectory() as tmp:
    with open(os.path.join(tmp, "tm15.csv"), "w") as fh:
        fh.write("# name: T-Motor 15x5 CF\n# air_density: 1.20\nThrottle;RPM;Thrust (g);Torque (N*m);Power (W)\n")
        for rpm, ct, cp in truth:
            n = rpm / 60.0
            thrust_g = ct * rho * n * n * D ** 4 / 9.80665e-3
            torque = cp * rho * n ** 3 * D ** 5 / (2 * math.pi * n)
            fh.write(f"50%;{rpm:.1f};{thrust_g:.9f};{torque:.12f};999\n")
    with open(os.path.join(tmp, "notorque.csv"), "w") as fh:
        fh.write("# name: X 10x5\nrpm,thrust (g),power (W)\n3000,300,40\n4000,500,80\n")
    tab, info = lk.find_prop("T-Motor 15x5 CF", data_folders=[tmp])
    err = max(max(abs(lk.static_coeffs(tab, r)[0] / ct - 1), abs(lk.static_coeffs(tab, r)[1] / cp - 1)) for r, ct, cp in truth)
    check("your table (thrust in g, torque in N m, semicolons) gives back its CT and CP; it is used first",
          err < 1e-6 and info["chosen"]["source"] == "user", f"(max diff {err:.1e})")
    try:
        lk.read_table(os.path.join(tmp, "notorque.csv"))
        check("a table with only electrical power is refused (it is not the propeller's power)", False)
    except ValueError:
        check("a table with only electrical power is refused (it is not the propeller's power)", True)

# 5. the ladder ------------------------------------------------------------------------------------------------------
spec = lk.PropSpec("APC 13x6.5E")
mk = lambda **kw: dict(dict(brand="APC", series="E", D_in=13.0, P_in=6.5), **kw)       # noqa: E731
tiers = [lk.tier_of(mk(), spec), lk.tier_of(mk(series="SF"), spec), lk.tier_of(mk(D_in=13.5, P_in=7.0), spec),
         lk.tier_of(mk(brand="Graupner", series="CAM"), spec), lk.tier_of(mk(D_in=16.0), spec),
         lk.tier_of(mk(brand="Graupner", D_in=13.5), spec)]
check("ladder: exact 0, other type 1, nearest size 2, other maker 3, too far / other maker other size: none",
      tiers == [0, 1, 2, 3, None, None], f"({tiers})")
_, i1 = lk.find_prop("APC 13x7E")
_, i2 = lk.find_prop("APC 14.2x7E")
ok3 = abs(lk.find_prop("APC 14.2x7E")[0].diameter_m - 14.2 * lk.INCH) < 1e-12
check("APC 13x7E (no E data) -> APC 13x7 of another type; APC 14.2x7E -> 14x7E rescaled to 14.2 in",
      i1["tier"] == 1 and i1["chosen"]["id"] == "apc:13x7" and i2["tier"] == 2 and ok3 and i2["warnings"],
      f"({i1['chosen']['id']}, {i2['chosen']['id']})")
try:
    lk.find_prop("APC 40x20E")
    check("nothing close (APC 40x20E): stop with the nearest ones listed", False)
except lk.LookupError_ as e:
    check("nothing close (APC 40x20E): stop with the nearest ones listed", "Nearest propellers" in str(e))
try:
    lk.find_prop("APC 13x7E", strict=True)
    check("prop_strict: no fallback", False)
except lk.LookupError_:
    check("prop_strict: no fallback", True)

# 6. comparison --------------------------------------------------------------------------------------------------------
tab, info = lk.find_prop("APC 13x6.5E")
cm = info["comparison"]
other = lk.find_prop("APC 13x6.5E", source="calculated")[0]
ct0, cp0 = lk.static_coeffs(tab, cm["rpm"])
ct1, cp1 = lk.static_coeffs(other, cm["rpm"])
o = cm["others"][0]
ok = (abs(o["d_ct"] - (ct1 / ct0 - 1)) < 1e-12 and abs(o["d_cp"] - (cp1 / cp0 - 1)) < 1e-12
      and abs(o["d_power"] - ((cp1 / ct1 ** 1.5) / (cp0 / ct0 ** 1.5) - 1)) < 1e-12)
lo = max(tab.rpm_levels[0], other.rpm_levels[0])
hi = min(tab.rpm_levels[-1], other.rpm_levels[-1])
check("reported differences = the two sources' CT, CP (and power at equal thrust) at a speed both cover",
      ok and lo <= cm["rpm"] <= hi, f"(at {cm['rpm']:.0f} rpm: CT {100 * o['d_ct']:+.1f}%, CP {100 * o['d_cp']:+.1f}%)")

# 7. battery label ---------------------------------------------------------------------------------------------------
p = lk.parse_pack("6S2P 10000mAh 25C LiPo 1.3kg")
pk = pr.Pack(dict(pack="6S2P 10000mAh 25C LiPo 1.3kg"), dict(usable_fraction=0.8))
ok = (p["series"], p["parallel"], p["capacity_ah"], p["mass_kg"]) == (6, 2, 10.0, 1.3)
check("label read: 6S2P, 10 Ah (the pack's), 1.3 kg", ok)
check("energy from the label = PyThrust's integral of the pack (within 0.5%)",
      abs(lk.pack_energy_wh(p) / pk.energy_wh - 1) < 0.005, f"({lk.pack_energy_wh(p):.1f} vs {pk.energy_wh:.1f} Wh)")
check("current limit = C rating x capacity; full-charge voltage = 6 x 4.2 V",
      abs(pk.max_current - 250.0) < 1e-9 and abs(pk.ocv(1.0) - 25.2) < 1e-9, f"({pk.max_current:.0f} A, {pk.ocv(1.0):.2f} V)")
sys.argv = ["opt.py", "--config", os.path.join(ROOT, "examples", "pythrust_hex13.yaml")]
os.environ.pop("DRONE_OPT_PROPULSION", None)
import opt                     # noqa: E402
check("the label's weight goes into the hub box (example: 1680 g)", abs(opt.battery_mass(opt.CFG) - 1.68) < 1e-12)

# 8. motor estimates ---------------------------------------------------------------------------------------------------
m, notes = lk.estimate_motor(dict(motor_kv=440, motor_max_current=30), 22.2)
ok = abs(m["motor_resistance"] * 30 * 30 / (22.2 * 30) - 0.15) < 1e-12 and abs(m["motor_no_load_current"] - 0.75) < 1e-12
t_est = dict(types["base"], propulsion=dict(motor_kv=440, motor_max_current=30, prop="APC 13x6.5E"))
d_est = pr.derive(dict(base=t_est), dict(base=6), bat, pw, 1.225, 40.0)["types"]["base"]
check("estimated motor: copper loss 15% at max current, I0 2.5%; PyThrust solves with them and says so",
      ok and len(notes) == 2 and np.isfinite(d_est["T_fwd"]) and len(d_est["motor_notes"]) == 2,
      f"({1000 * m['motor_resistance']:.0f} mOhm, {m['motor_no_load_current']:.2f} A, max {d_est['T_fwd']:.1f} N)")

# version 3.6: blade counts, battery labels as they are printed, one resistance per motor
check("'5x4.3x3', '5x4.3-3' and '5x4.3 tri-blade' are three-blade propellers",
      all(lk.PropSpec(t).blades == 3 for t in ("5x4.3x3", "HQProp 5x4.3x3", "5x4.3-3", "5x4.3 tri-blade"))
      and lk.PropSpec("APC 13x6.5E").blades == 2 and lk.PropSpec("5x3x2").series is None)
two = dict(brand="HQProp", series="", D_in=5.0, P_in=4.3, kind="measured", id="two", source="uiuc")
three = dict(brand="Gemfan", series="-3", D_in=5.0, P_in=4.3, kind="calculated", id="three", source="uiuc")
want = lk.PropSpec("5x4.3x3")
check("data with the typed blade count goes first", lk._rank(three, want) < lk._rank(two, want)
      and lk.tier_of(three, want) == 0)
p = lk.parse_pack("6S 10,000mAh 35-70C 1.3kg")
check("'10,000mAh 35-70C': 10 Ah and the continuous 35C", p["capacity_ah"] == 10.0 and p["c_rating"] == 35.0)
check("'60C/120C': the continuous 60C", lk.parse_pack("4S 1500mAh 60C/120C")["c_rating"] == 60.0)
kw, _ = lk.pack_cell(lk.parse_pack("6S 5000mAh 50C 100A"))
check("a label with C rating and amperes: the lower limit counts", abs(kw["max_current_a"] - 100.0) < 1e-9)
m1, _ = lk.estimate_motor(dict(motor_kv=440, motor_max_current=30, motor_rated_voltage=22.2), 22.2)
m2, _ = lk.estimate_motor(dict(motor_kv=440, motor_max_current=30, motor_rated_voltage=22.2), 14.8)
check("with motor_rated_voltage the estimated resistance does not depend on the battery",
      m1["motor_resistance"] == m2["motor_resistance"])

print("lookup checks:", "ALL PASSED" if fails == 0 else f"{fails} FAILED")
sys.exit(1 if fails else 0)
