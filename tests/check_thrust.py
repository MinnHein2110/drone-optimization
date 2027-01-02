"""
Checks of the thrust table from part names (thrust.py) and the ESC size, version 3.13: the data file against physics, names, a real
test given back unchanged, the estimate against every real test it was not allowed to see, 3D propellers against the published numbers for
the Gemfan 513D, the ESC size against Ohm's law and against unseen amps, and opt.py's config with thrust_table: auto.
"""
import contextlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import numpy as np                      # noqa: E402
import yaml                             # noqa: E402
import thrust as th                     # noqa: E402
import propulsion as pr                 # noqa: E402

TMP = tempfile.mkdtemp()
fails = 0


def check(name, cond, detail=""):
    global fails
    fails += not cond
    print(f"  {'PASS' if cond else 'FAIL'}  thrust table: {name}" + (f" ({detail})" if detail else ""))


def refused(f, word):
    try:
        f()
    except ValueError as e:
        return word in str(e)
    return False


def power_at(rows, newton):
    return float(np.exp(np.interp(math.log(newton), np.log(rows["thrust"]), np.log(rows["watts"]))))


# --- the data file ----------------------------------------------------------------------------------------------------------
tests = th.load_tests()
check("the data file is read", len(tests) > 500 and sum(len(t.thrust) for t in tests) > 3500, f"{len(tests)} tests, {sum(len(t.thrust) for t in tests)} rows")
check("every test has a link", all(t.source.startswith("http") for t in tests))
worst = max(float(np.max(t.thrust ** 1.5 / np.sqrt(2 * t.rho * math.pi * (t.d * th.INCH / 2) ** 2) / t.watts)) for t in tests)
check("no test beats an ideal propeller", worst < 0.8, f"best total efficiency {worst:.2f}")
check("no test runs faster than KV x volts", all(np.nanmax(t.rpm / (t.kv * t.volts)) < 1.05 for t in tests if np.isfinite(t.rpm).any()))

# --- names ------------------------------------------------------------------------------------------------------------------
m = th.Motor("brotherhobby LPD2306.5 2000 kv")
check("a motor is found however it is typed", m.key == ("brotherhobby", "lpd2306.5") and m.kv == 2000)
check("V2306 V3 is not V2306 V2", th.Motor("T-Motor Velox V2306 V3 1950KV").key == ("tmotor", "v2306v3") and th.Motor("T-Motor V2306 V2 1950KV").key == ("tmotor", "v2306v2"))
check("an unknown model is not taken for a similar one", th.Motor("T-Motor V2306 V9 1950KV").key is None)
p = th.Prop("Gemfan 513D 5.1x3.5x3 3D")
check("size, blades and 3D are read", (p.d, p.p, p.blades, p.three_d) == (5.1, 3.5, 3, True))
check("the 3D in 513D alone does not make a propeller 3D", not th.Prop("Gemfan 513D 5.1x3.5x3").three_d)
check("a tested propeller needs no size", (th.Prop("T-Motor T5147-3").d, th.Prop("T-Motor T5147-3").p) == (5.1, 4.7))
check("millimetres", abs(th.Prop("129x89 mm").d - 5.079) < 0.01)
check("a name without a size is refused with help", refused(lambda: th.Prop("Gemfan 513D"), "diameter x pitch"))
check("a motor without KV is refused", refused(lambda: th.make("BrotherHobby LPD 2306.5", "5x4x3", rated_voltage=22.2), "KV"))
check("an unknown motor needs its weight", refused(lambda: th.make("Nobody X1 2000KV", "5x4x3", rated_voltage=22.2), "weight"))

# --- a real test ------------------------------------------------------------------------------------------------------------
real = th.make("T-Motor V2306 V3 1950KV", "T-Motor T5147-3", rated_voltage=22.2)
src = next(t for t in tests if t.mkey == ("tmotor", "v2306v3") and t.kv == 1950 and t.prop.startswith("T5147"))
spec = pr.MotorSpec(kv_rpm_per_v=1950, resistance_ohm=real["R"], no_load_current_a=real["I0"], current_max_a=math.inf)
prop, motor, info = pr.read_thrust_table(dict(name="x", kind=real["kind"], text=real["text"], warnings=[]), spec, real["R"], 1.225, 5.1 * th.INCH)
unit = pr.Unit("u", 1, prop, motor, {}, 0.004, 0.034, 0.03, 0.13)
top = unit.at(1.0, float(src.volts[-1]), 1.225)
check("a real test is used when there is one", real["kind"] == "measured" and info["chosen"]["kind"] == "measured")
check("and gives the maker's thrust and watts back", abs(top.thrust_n / src.thrust[-1] - 1) < 0.01 and abs(top.battery_power_w / src.watts[-1] - 1) < 0.01,
      f"{top.thrust_n:.2f} N / {src.thrust[-1]:.2f} N, {top.battery_power_w:.0f} W / {src.watts[-1]:.0f} W")

# --- what was learned -----------------------------------------------------------------------------------------------------------
import thrust_model as tm               # noqa: E402
kept = th.model()
check("the kept result belongs to the data files", json.load(open(th.LEARNED))["data"] == tm.fingerprint((th.TESTS, th.SPECS)))
few = [t for t in tests if 4.5 < t.d <= 5.5][::12]                                     # learns again from a few tests: the whole way, in seconds
small_model = tm.Model(few, th.load_specs())
again = tm.Model(few, th.load_specs(), small_model.to_keep())
pair = (("tmotor", "v2306v3"), 1950, [(th.Prop("5x4.3x3"), None, 23.4, None)], 33.0, 0.06, 1.2)
one, two = small_model.full_throttle(*pair), again.full_throttle(*pair)
check("learning works from other data, and the kept numbers give the same model", 8 < one["thrust"][0] < 25 and all(abs(one[k][0] / two[k][0] - 1) < 1e-9 for k in tm.TARGETS),
      f"{len(few)} tests, {one['thrust'][0]:.1f} N; all {len(kept.tests)} tests: {kept.full_throttle(*pair)['thrust'][0]:.1f} N")
check("a motor with related tests is more certain than without", all(np.nanmedian(kept.hidden(k)[1]) > 1.2 * np.nanmedian(kept.hidden_one(k)[1]) for k in tm.TARGETS))
odd, usual = kept.full_throttle(None, 6000, [(th.Prop("2x1.5x4"), None, 7.4, None)], 6.0, 0.25, 0.5)["watts"][1], kept.full_throttle(*pair)["watts"][1]
check("a pair unlike any test is called less certain", odd[1] > usual[1] and odd[0] is None and usual[0] < usual[1], f"{odd[1]:.2f} against {usual[1]:.2f}")

# --- the estimate against tests it did not see --------------------------------------------------------------------------------
with contextlib.redirect_stdout(io.StringIO()):
    result = th.check()
for mode, k, half, most in (("motor", "thrust", 3, 9), ("motor", "part", 4, 13), ("new motor", "thrust", 7.5, 21), ("new motor", "part", 9.5, 30)):      # as in the README
    a = 100 * np.abs(np.expm1(result[mode][k][np.isfinite(result[mode][k])]))
    check(f"errors on {len(a)} hidden tests ({mode}, {k})", np.median(a) < half and np.percentile(a, 90) < most, f"half within {np.median(a):.1f}%, nine of ten within {np.percentile(a, 90):.0f}%")

# --- tests that are in no data file of the estimate ---------------------------------------------------------------------------
said = []
unseen = th.compare(th.UNSEEN, out=said.append)
own = {(t.mkey, t.kv, t.d, t.p, t.blades) for t in tests}
check("unseen tests: none is in motor_tests.csv", len(unseen) > 170 and not any((g["test"].mkey, g["test"].kv, g["test"].d, g["test"].p, g["test"].blades) in own for g in unseen),
      f"{len(unseen)} tests")
far = np.abs([g["thrust"] for g in unseen]) * 100
check("unseen tests: thrust errors are what the README says", np.median(far) < 13 and np.percentile(far, 90) < 27, f"half within {np.median(far):.0f}%, nine of ten within {np.percentile(far, 90):.0f}%")
check("unseen tests: the table is printed", any(s.startswith("all") for s in said) and any(s.startswith("new motor") for s in said))
check("unseen tests: no motor family was learned from", not {tm.family(g["test"]) for g in unseen} & {tm.family(t) for t in tests})
short = np.mean([g["esc"] < g["real_amps"] for g in unseen])
check("unseen tests: the ESC is big enough as often as promised", short <= 0.03, f"too small in {100 * short:.1f}% of {len(unseen)}, promised {100 - th.CONFIDENCE:g}%")
g = unseen[0]
check("unseen tests: an error is estimate / test - 1", abs(g["thrust_g"] * th.GRAM / g["test"].thrust[-1] - 1 - g["thrust"]) < 1e-9)

# --- 3D propellers: nothing in thrust.py was fitted to these ------------------------------------------------------------------
mine = th.make("BrotherHobby LPD 2306.5 2000KV", "Gemfan 513D 5.1x3.5x3 3D", rated_voltage=22.2)
est = th.estimate(m, p, 23.4)["rows"]
check("a 3D propeller is marked as an estimate", mine["kind"] == "estimate" and "ESTIMATE" in mine["text"].splitlines()[0])
check("513D on the LPD motor: 12.6 N published (arXiv 2209.10024)", abs(est["thrust"][-1] / 12.6 - 1) < 0.15, f"estimate {est['thrust'][-1]:.1f} N")
quad = th.estimate(th.Motor("T-Motor F60 PRO V 1950KV"), p, 23.4)["rows"]
pairs = [(1.05 * 9.81 / 4, 88.0), (1.27 * 9.81 / 4, 121.0)]
check("513D quadcopter: hover watts per motor (PMC12606098, whole drone)", all(1.05 < w / power_at(quad, n) < 1.27 for n, w in pairs),
      ", ".join(f"{power_at(quad, n):.0f} / {w:.0f} W at {n:.1f} N" for n, w in pairs))
rt, rq, _ = th.symmetric_ratio(5.1, 3.5, 3.0, 0.16, 30000)
check("a symmetric blade gives less thrust and needs less torque", 0.55 < rt < 0.9 and 0.6 < rq < 1.0 and rq > rt, f"{rt:.2f} x, {rq:.2f} x")

# --- known tests of the motor (version 3.12) ----------------------------------------------------------------------------------
pairs = lambda n: th.compare(th.UNSEEN, out=said.append, known=n)                                                                # noqa: E731
one_known = pairs(1)
before = {id(g["test"]): g for g in unseen}
far = lambda r, k: np.percentile(np.abs([g[k] for g in r if g[k] is not None]) * 100, 90)                                         # noqa: E731
same = [before[id(g["test"])] for g in one_known]
check("one known test of the motor helps with other propellers", all(far(one_known, k) < 0.75 * far(same, k) for k in ("thrust", "amps")),
      ", ".join(f"{k} nine of ten within {far(one_known, k):.0f}% instead of {far(same, k):.0f}%" for k in ("thrust", "amps", "power")) + f", {len(one_known)} tests")
short = np.mean([g["esc"] < g["real_amps"] for g in one_known])
check("and the ESC is still big enough", short <= 0.03, f"too small in {100 * short:.1f}%")
typed = "Gemfan 513D 5.1x3.5x3 3D, 23.5 V, 1250 g, 42 A"
fit = th.estimate(m, p, 23.5, known=[th.Known(typed)])
check("a known test of the pair itself is given back, also of a 3D propeller", abs(fit["rows"]["thrust"][-1] / th.GRAM / 1250 - 1) < 0.03 and abs(fit["rows"]["watts"][-1] / 23.5 / 42 - 1) < 0.04,
      f"{fit['rows']['thrust'][-1] / th.GRAM:.0f} g, {fit['rows']['watts'][-1] / 23.5:.1f} A")
check("a known test that is in the data already changes nothing", np.allclose(th.estimate(m, p, 23.4, known=[th.Known("HQ 5.1x4.1x3, 23.7 V, 2048 g, 52.9 A")])["rows"]["watts"], est["watts"]))
new = th.make("Nobody X1 2000KV", "HQ 5x4.3x3", rated_voltage=22.2, mass=0.033, known=["HQ 5x4x3, 23.4 V, 1.3 kg, 800 W"])
check("it works for a motor nobody tested", "corrected with your test" in new["text"])
check("a known test without volts, or with impossible numbers, is refused", refused(lambda: th.Known("HQ 5x4x3, 1300 g"), "volts") and refused(lambda: th.Known("HQ 5x4x3, 23 V, 2500 g, 20 A"), "check the numbers")
      and refused(lambda: th.Known("HQ 5x4x3, 23 V, many g"), "not understood"))

# --- ESC --------------------------------------------------------------------------------------------------------------------
e = pr.esc_size(unit, 25.2, 1.225, real["esc_margin"])
margins = [real["esc_margin"], mine["esc_margin"], kept.spare_any(th.CONFIDENCE)]
check("ESC: a tested pair needs less to spare", 1.0 < margins[0] < min(margins[1:]) and max(margins) < 2.0, "tested pair {:.2f} x, 513D estimate {:.2f} x, unknown {:.2f} x".format(*margins))
check("ESC: a higher confidence asks for more", kept.spare(mine["unsure"], 90) < kept.spare(mine["unsure"], 98) < kept.spare(mine["unsure"], 99.5))
check("ESC: full-throttle amps x the margin, rounded up", e["size"] in pr.ESC_SIZES and e["margin"] * e["amps"] <= e["size"] < e["margin"] * e["amps"] + 20, f"{e['amps']:.1f} A -> {e['size']} A")
op = unit.at(1.0, 25.2, 1.225)
check("ESC: amps follow Ohm's law", abs(e["amps"] - (25.2 - op.rpm / motor.kv_rpm_per_v) / real["R"]) < 0.02 * e["amps"])
small = pr.Unit("u", 1, prop, motor, {"esc_max_current": 20}, 0.004, 0.034, 0.03, 0.13)
e2 = pr.esc_size(small, 25.2, 1.225, real["esc_margin"], 20)
check("ESC: a typed one still limits the thrust and is called too small", small.i_limit == 20 and e2["size"] == e["size"] and "too small" in e2["warnings"][0])

# --- opt.py ------------------------------------------------------------------------------------------------------------------
cfg = dict(rotors=dict(count=8), propeller=dict(mass=0.0044), motor=dict(max_thrust_reverse=1), hub=dict(mass=0.5),
           propulsion=dict(thrust_table="auto", motor="BrotherHobby LPD 2306.5 2000KV", prop="Gemfan 513D 5.1x3.5x3 3D", esc_max_current="auto", known_tests=["HQ 5x4.3x3, 23.7 V, 1700 g, 44 A"]),
           battery=dict(pack="6S 5000mAh 100C 750g"))
path = os.path.join(TMP, "auto.yaml")
with open(path, "w") as fh:
    yaml.safe_dump(cfg, fh)
code = ("import json,opt,yaml; t=opt.ROTOR_TYPES['base']; opt.print_rotor_table(8); yaml.safe_dump(opt.CFG, open(r'%s','w')); "
        "print('@'+json.dumps([t['T_fwd'],t['T_rev'],t['D_prop'],t['m_motor'],opt.CFG['propeller']['pitch'],opt.CFG['power']['reverse_power_factor'],t['derived']['esc']['size'],opt.CFG['propulsion']['thrust_table']['text']]))")


def run(config, saved):
    r = subprocess.run([sys.executable, "-c", "import sys; sys.argv=['opt.py','--config',r'%s']; " % config + code % saved], cwd=ROOT, capture_output=True, text=True)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("@")]
    return (json.loads(line[0][1:]) if line else None), r.stdout + r.stderr


got, text = run(path, os.path.join(TMP, "used.yaml"))
check("opt.py loads thrust_table: auto", got is not None, "" if got else text[-400:])
if got:
    check("prop size, pitch and motor weight are filled in", abs(got[2] - 0.12954) < 1e-6 and abs(got[4] - 0.0889) < 1e-6 and abs(got[3] - 0.034) < 1e-9)
    check("a 3D propeller pushes equally both ways", got[0] == got[1] and got[5] == 1.0)
    check("the report shows the ESC and the estimate", "ESC: " in text and "ESTIMATE, not a measurement" in text and "corrected with your test" in got[7], f"{got[6]} A")
    again, text2 = run(os.path.join(TMP, "used.yaml"), os.path.join(TMP, "used2.yaml"))
    check("the saved config gives the same numbers", again == got, "" if again else text2[-400:])
cfg["propeller"]["diameter"] = 0.2
with open(path, "w") as fh:
    yaml.safe_dump(cfg, fh)
check("a typed diameter that does not fit the name is refused", "propeller.diameter says" in run(path, os.path.join(TMP, "u.yaml"))[1])

lpd = [t for t in tests if t.mkey == ("brotherhobby", "lpd2306.5")]
check("the LPD 2306.5 tables have all throttle steps (version 3.13)", len(lpd) >= 2 and all(len(t.thrust) >= 5 for t in lpd if t.pkey[0].startswith("hq")), ", ".join(f"{t.kv:g}KV: {len(t.thrust)}" for t in lpd))
light = kept.hidden("light")[0][(kept.c["d"] > 4.5 * th.INCH) & (kept.c["d"] <= 5.5 * th.INCH)]
light = 100 * np.expm1(light[np.isfinite(light)])
check("power at light load is not far off for 5 inch (version 3.13)", abs(np.median(light)) < 5 and np.percentile(np.abs(light), 90) < 25, f"{len(light)} hidden tests: middle {np.median(light):+.0f}%, nine of ten within {np.percentile(np.abs(light), 90):.0f}%")
lab = [t for t in tests if t.note.startswith("bench: ")]
check("tests of an independent bench count as that bench, not as the maker", len(lab) > 100 and len({tm.bench(t) for t in lab}) == 1 and len({t.mkey[0] for t in lab}) > 2)

print("thrust table: all passed" if not fails else f"thrust table: {fails} FAILED")
sys.exit(1 if fails else 0)
