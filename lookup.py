"""
Look up motor, propeller and battery data from the numbers printed on the parts (version 3.5).

Instead of a data file, a config can now say what is written on the part or in the shop listing:

    propulsion:
      prop: "APC 13x6.5E"                 # maker + diameter x pitch (inches) + type letters
    battery:
      pack: "6S 5000mAh 50C 750g"         # cells, capacity, C rating, weight

Propellers.  Every source that has the propeller is found and compared, and the most trustworthy one is used:

    APC        calculated by the maker for every APC propeller (about 440).  Downloaded once (8 MB) from
               apcprop.com into the data folder below; APC allows that for your own non-commercial use, so the
               files are not shipped with this code.
    UIUC       University of Illinois wind-tunnel tests (measured; about 260 static tests of APC, Aeronaut,
               Graupner, GWS, Master Airscrew ... propellers).  The index (4 web pages) is read once and each
               test file (under 1 kB) is fetched when it is needed.  Please cite the UIUC Propeller Data Site if
               you publish results that use it.
    your own   test-stand tables (CSV) or APC / UIUC files that you put in a folder (propulsion.prop_data_dir,
               or a folder called prop_data next to the config).  Maker tables (T-Motor, KDE, ...) and Tyto /
               RCbenchmark exports go here; see the CSV format in read_table() below.

The order of preference ("the ladder"):

    1. the same maker, size and type: your own test, then a UIUC test, then APC's calculation
    2. the same maker and size, another type (e.g. 13x6.5 SF for 13x6.5 E)
    3. the same maker and type, the nearest size (diameter within 8 %, pitch within 25 %): its coefficients are
       used at the size you typed
    4. another maker's propeller of the same size
    5. nothing close enough: stop, list the nearest ones, and say how to give the data by hand

When several sources have the same propeller, their static thrust and power coefficients are compared at a
common speed and the differences are reported ("data quality"), so you can see how sure the numbers are.

Batteries: parse_pack() turns a label into a PyThrust cell model (generic LiPo / LiHV / Li-ion discharge curves,
internal resistance estimated from the capacity unless you give it).  Motors: estimate_motor() fills a missing
winding resistance or no-load current from typical ratios, and says so.

The data folder is ~/.drone_opt/data (on Windows C:\\Users\\<you>\\.drone_opt\\data), or $DRONE_OPT_DATA.

    python lookup.py "APC 13x6.5E"          every match, the comparison and the choice
    python lookup.py "13x6.5" --near 10     the 10 nearest propellers of any maker
    python lookup.py --pack "6S 5000mAh 50C 750g"
    python lookup.py --update               download the indexes again
"""
import argparse
import csv
import io
import json
import math
import os
import re
import sys
import urllib.error
import urllib.request
import zipfile

INCH = 0.0254
APC_PAGE = "https://www.apcprop.com/technical-information/file-downloads/"
APC_FALLBACK = "https://www.apcprop.com/wp-content/uploads/2026/02/PERFILES_WEB-202602.zipx"
UIUC_BASE = "https://m-selig.ae.illinois.edu/props/"
UIUC_VOLUMES = (1, 2, 3, 4)
USER_AGENT = "drone-opt-lookup/3.5 (+propeller data lookup)"

KIND_RANK = {"user": 0, "measured": 1, "calculated": 2}
EXACT_TOL_IN = 0.06          # inches: closer than this counts as the same size
NEAR_D, NEAR_P = 0.08, 0.25  # relative diameter / pitch difference allowed for "nearest size"
DISAGREE_WARN = 0.10         # sources that differ by more than this get a warning

TIER_TEXT = {
    0: "exact match",
    1: "same maker and size, another type",
    2: "nearest size of the same maker and type (its coefficients used at the size you typed)",
    3: "another maker's propeller of the same size",
}


class LookupError_(Exception):
    """Raised when no data can be found (the message says what to do)."""


# -----------------------------------------------------------------------------
# Data folder and downloads
# -----------------------------------------------------------------------------
def data_dir():
    d = os.environ.get("DRONE_OPT_DATA") or os.path.join(os.path.expanduser("~"), ".drone_opt", "data")
    os.makedirs(d, exist_ok=True)
    return d


def _atomic_write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def _fetch(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


# -----------------------------------------------------------------------------
# What the user typed
# -----------------------------------------------------------------------------
_SIZE_RE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(mm)?\s*[xX\u00d7*]\s*(\d+(?:\.\d+)?)\s*(mm)?")

_BRANDS = {
    "apc": "APC", "apcprop": "APC", "apcpropellers": "APC", "landingproducts": "APC",
    "tmotor": "T-Motor", "tiger": "T-Motor", "kde": "KDE", "kdedirect": "KDE", "dji": "DJI",
    "gemfan": "Gemfan", "hqprop": "HQProp", "hq": "HQProp", "xoar": "Xoar", "mejzlik": "Mejzlik",
    "falcon": "Falcon", "aeronaut": "Aeronaut", "graupner": "Graupner", "gws": "GWS",
    "masterairscrew": "Master Airscrew", "ma": "Master Airscrew", "kyosho": "Kyosho", "kavon": "Kavon",
    "zingali": "Zingali", "revup": "Rev Up", "eflite": "E-Flite", "microinvent": "Micro Invent",
    "plantraco": "Plantraco", "vapor": "Vapor", "union": "Union", "crazyflie": "Crazyflie", "kp": "KP",
}

# APC type letters, and the words people use for them
_APC_SERIES_WORDS = [
    (("thinelectric", "electric", "e"), "E"), (("slowflyer", "slowfly", "sf"), "SF"),
    (("multirotor", "multicopter", "mr"), "MR"), (("sport", "glow", ""), ""),
]

# UIUC file-name prefix -> (maker, type)
_UIUC_PREFIX = {
    "apce": ("APC", "E"), "apcsf": ("APC", "SF"), "apcsp": ("APC", ""), "apccf": ("APC", "C"),
    "apcff": ("APC", "FF"), "apc29ff": ("APC", "FF"),
    "ance": ("Aeronaut", "CAM ELECTRIC"), "ancf": ("Aeronaut", "CAM FOLDING"),
    "gwsdd": ("GWS", "DD"), "gwssf": ("GWS", "SF"),
    "grsn": ("Graupner", "SUPER NYLON"), "grcp": ("Graupner", "CAM"), "grcsp": ("Graupner", "CAM SLIM"),
    "ma": ("Master Airscrew", ""), "mae": ("Master Airscrew", "ELECTRIC"), "magf": ("Master Airscrew", "GF"),
    "mas": ("Master Airscrew", "SCIMITAR"), "kyosho": ("Kyosho", ""), "kavfk": ("Kavon", "FK"),
    "zin": ("Zingali", ""), "rusp": ("Rev Up", "SPORT"), "ef": ("E-Flite", ""), "kpf": ("KP", ""),
    "mi": ("Micro Invent", ""), "mit": ("Micro Invent", "T"), "pl": ("Plantraco", ""), "vp": ("Vapor", ""),
    "union": ("Union", ""), "cfnq": ("Crazyflie", ""), "da4002": ("DA4002", ""), "da4022": ("DA4022", ""),
    "da4052": ("DA4052", ""), "nr640": ("NR640", ""),
}


def _key(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def canonical_brand(text):
    k = _key(text)
    if not k:
        return None
    if k in _BRANDS:
        return _BRANDS[k]
    for alias, name in _BRANDS.items():           # "APC Propellers 13x..." -> APC
        if len(alias) >= 3 and k.startswith(alias):
            return name
    return str(text).strip()


def canonical_series(brand, text):
    """Type letters in one spelling: APC 'thin electric' / 'e' -> 'E'; other makers: upper case."""
    if text is None:
        return None
    raw = str(text).strip()
    blades = ""
    m = re.match(r"\s*[xX\u00d7*]\s*([2-8])(?![\d.])", raw)    # "5x4.3x3": three blades (version 3.6)
    if m:
        blades = f"-{m.group(1)}"
        raw = raw[m.end():]
    m = re.search(r"-\s*(\d)\s*$", raw)            # APC "9x6-4": four blades
    if m:
        blades = blades or f"-{m.group(1)}"
        raw = raw[:m.start()]
    raw = re.sub(r"\btri-?\s*blades?\b", "3-blade", raw, flags=re.I)
    blades = "" if blades == "-2" else blades      # two blades is the normal case and is not written
    raw = raw.strip("-_, ")
    m = re.search(r"(\d)\s*(?:-?\s*blades?|b)\b", raw, re.I)
    if m and int(m.group(1)) >= 3:
        blades = blades or f"-{m.group(1)}"
        raw = (raw[:m.start()] + raw[m.end():]).strip()
    if brand == "APC":
        k = _key(raw)
        for words, code in _APC_SERIES_WORDS:
            if k in words:
                return code + blades
        return raw.upper().replace(" ", "") + blades
    return re.sub(r"\s+", " ", raw.upper()) + blades


def blades_of(series):
    """Blade count in a type code: 'E-3' -> 3; no count written means 2."""
    m = re.search(r"-(\d)$", series or "")
    return int(m.group(1)) if m else 2


class PropSpec:
    """'APC 13x6.5E' -> maker APC, 13 in x 6.5 in, type E."""

    def __init__(self, text):
        self.text = str(text).strip()
        m = _SIZE_RE.search(self.text)
        if not m:
            raise ValueError(f"propeller '{self.text}': write the size as diameter x pitch in inches, "
                             "e.g. 'APC 13x6.5E', 'T-Motor 15x5' or '13x6.5'")
        d, p = float(m.group(1)), float(m.group(3))
        if m.group(2) or m.group(4) or "mm" in self.text[m.end():m.end() + 4].lower():
            d, p = d / 25.4, p / 25.4
        if not (0.5 <= d <= 80 and 0 < p <= 80):
            raise ValueError(f"propeller '{self.text}': {d:g} x {p:g} in is not a propeller size")
        self.diameter_in, self.pitch_in = d, p
        self.brand = canonical_brand(self.text[:m.start()].strip(" -_,"))
        rest = self.text[m.end():].strip()
        rest = re.sub(r"^mm\b", "", rest, flags=re.I).strip()
        self.series = canonical_series(self.brand, rest) if rest else None
        if not self.series and re.fullmatch(r"(?:[xX\u00d7*]|-)\s*2", rest):
            self.series = None                        # "5x3x2" says two blades, not which type
        self.blades = blades_of(self.series)
        self.only_blades = bool(self.series and re.fullmatch(r"-\d", self.series))     # a blade count, no type letters

    @property
    def diameter_m(self):
        return self.diameter_in * INCH

    def __str__(self):
        s = f"{self.brand + ' ' if self.brand else ''}{self.diameter_in:g}x{self.pitch_in:g}"
        return s + (self.series or "")


def prop_diameter_m(text):
    """Diameter [m] of a typed propeller, without any lookup."""
    return PropSpec(text).diameter_m


# -----------------------------------------------------------------------------
# Sources: each returns a list of entries (dicts) and loads one entry into a TablePropeller
# -----------------------------------------------------------------------------
def _entry(source, ident, brand, series, d_in, p_in, kind, label, **kw):
    e = dict(source=source, id=ident, brand=brand, series=series, D_in=float(d_in), P_in=float(p_in), kind=kind,
             label=label)
    e.update(kw)
    return e


class ApcSource:
    name = "apc"

    def __init__(self, folder=None):
        self.dir = os.path.join(folder or data_dir(), "apc")

    def _zip_path(self):
        idx = os.path.join(self.dir, "index.json")
        if os.path.isfile(idx):
            with open(idx, encoding="utf-8") as fh:
                z = json.load(fh).get("zip")
            if z and os.path.isfile(os.path.join(self.dir, z)):
                return os.path.join(self.dir, z)
        return None

    def update(self):
        try:
            page = _fetch(APC_PAGE).decode("utf-8", "ignore")
            urls = sorted(set(re.findall(r"https?://[^\"' ]*PERFILES_WEB[^\"' ]*\.zipx?", page)))
            url = urls[-1] if urls else APC_FALLBACK
        except (urllib.error.URLError, OSError):
            url = APC_FALLBACK
        data = _fetch(url, timeout=300)
        name = url.rsplit("/", 1)[-1]
        _atomic_write(os.path.join(self.dir, name), data)
        entries = self._index_zip(os.path.join(self.dir, name))
        _atomic_write(os.path.join(self.dir, "index.json"),
                      json.dumps(dict(zip=name, url=url, entries=entries), indent=1).encode())
        return entries

    @staticmethod
    def _index_zip(path):
        out = []
        with zipfile.ZipFile(path) as z:
            for member in z.namelist():
                base = member.rsplit("/", 1)[-1]
                if not (base.upper().startswith("PER3_") and base.lower().endswith(".dat")) or "MARINE" in member.upper():
                    continue
                first = z.read(member)[:200].decode("latin1").strip().splitlines()[0]
                title = first.split("(")[0].strip() if not re.match(r"^\S+\(", first) else first.split()[0]
                m = _SIZE_RE.match(title)
                if not m:
                    continue
                series = canonical_series("APC", title[m.end():])
                out.append(_entry("apc", "apc:" + title, "APC", series, m.group(1), m.group(3), "calculated",
                                  f"APC {title} (APC's calculated performance file)", member=member, title=title))
        return out

    def entries(self, allow_download=True):
        idx = os.path.join(self.dir, "index.json")
        if os.path.isfile(idx) and self._zip_path():
            with open(idx, encoding="utf-8") as fh:
                return json.load(fh)["entries"]
        if not allow_download:
            return []
        print("  downloading APC's propeller performance files once (about 8 MB) ...", file=sys.stderr)
        return self.update()

    def file(self, e):
        path = os.path.join(self.dir, "files", e["member"].rsplit("/", 1)[-1])
        if not os.path.isfile(path):
            with zipfile.ZipFile(self._zip_path()) as z:
                _atomic_write(path, z.read(e["member"]))
        return path

    def load(self, e):
        from pythrust.io import read_apc
        return read_apc(self.file(e))


class UiucSource:
    name = "uiuc"

    def __init__(self, folder=None):
        self.dir = os.path.join(folder or data_dir(), "uiuc")

    def update(self):
        entries = []
        for v in UIUC_VOLUMES:
            page = _fetch(f"{UIUC_BASE}volume-{v}/propDB-volume-{v}.html").decode("latin1")
            entries += self._index_page(page, v)
        _atomic_write(os.path.join(self.dir, "index.json"), json.dumps(dict(entries=entries), indent=1).encode())
        return entries

    @staticmethod
    def _index_page(page, volume):
        import html as _html
        out, heading = [], None
        for line in page.splitlines():
            for m in re.finditer(r'<font color="#047"><b>([^<]+)</b></font>', line):
                heading = _html.unescape(m.group(1)).strip()
            for m in re.finditer(r'href="data/([^"]+_static_[^"]+\.txt)"', line):
                fname = m.group(1)
                e = UiucSource.parse_name(fname, heading)
                if e is None:
                    continue
                e.update(url=f"{UIUC_BASE}volume-{volume}/data/{fname}", volume=volume,
                         label=f"UIUC wind-tunnel test: {e['brand']} {e['D_in']:g}x{e['P_in']:g}{e['series'] or ''} "
                               f"(volume {volume}, {fname})")
                out.append(e)
        return out

    @staticmethod
    def parse_name(fname, heading=None):
        stem = fname.rsplit(".", 1)[0]
        parts = stem.split("_")
        prefix = parts[0].lower()
        if prefix not in _UIUC_PREFIX or len(parts) < 3:
            return None
        brand, series = _UIUC_PREFIX[prefix]
        m = re.match(r"^(\d+(?:\.\d+)?)x(\d+(?:\.\d+)?)$", parts[1])
        if not m:
            return None
        d_txt, p_txt = m.group(1), m.group(2)
        d, p = float(d_txt), float(p_txt)
        mm = False
        hm = _SIZE_RE.search(heading or "")
        if hm and re.sub(r"\D", "", hm.group(1) + hm.group(3)) == re.sub(r"\D", "", d_txt + p_txt):
            d, p = float(hm.group(1)), float(hm.group(3))           # the web page keeps the decimal point
            mm = bool(hm.group(2) or hm.group(4)) or "mm" in (heading or "").lower()
        else:                                                        # file names drop it: 13x65 = 13 x 6.5
            if "." not in d_txt and d > 30:
                d = d / 10.0
            if "." not in p_txt and p >= 10 and p > 1.5 * d:
                p = p / 10.0
        if mm:
            d, p = d / 25.4, p / 25.4
        extra = [x for x in parts[2:] if x != "static" and not re.match(r"^\d+[a-z]{2}$", x)]
        for x in extra:
            if re.match(r"^[34]b$", x):
                series = (series or "") + "-" + x[0]
        return _entry("uiuc", "uiuc:" + stem, brand, series, d, p, "measured", "", file=fname,
                      specimen=next((x for x in extra if x.startswith("spec")), None))

    def entries(self, allow_download=True):
        idx = os.path.join(self.dir, "index.json")
        if os.path.isfile(idx):
            with open(idx, encoding="utf-8") as fh:
                return json.load(fh)["entries"]
        if not allow_download:
            return []
        print("  reading the UIUC propeller database index once (4 web pages) ...", file=sys.stderr)
        return self.update()

    def file(self, e):
        path = os.path.join(self.dir, "files", e["file"])
        if not os.path.isfile(path):
            _atomic_write(path, _fetch(e["url"]))
        return path

    def load(self, e):
        from pythrust.io import read_uiuc_performance
        return read_uiuc_performance(e["D_in"] * INCH, static=self.file(e))


# ---- your own tables ---------------------------------------------------------------------------------------------
_THRUST_UNITS = {"n": 1.0, "g": 9.80665e-3, "gf": 9.80665e-3, "gram": 9.80665e-3, "grams": 9.80665e-3,
                 "kg": 9.80665, "kgf": 9.80665, "lbf": 4.448222, "lb": 4.448222, "ozf": 0.2780139, "oz": 0.2780139}
_TORQUE_UNITS = {"nm": 1.0, "nmm": 1e-3, "ozin": 7.0615518e-3, "kgfcm": 0.0980665, "kgcm": 0.0980665,
                 "gfcm": 9.80665e-5, "gcm": 9.80665e-5, "lbfin": 0.112984829, "lbin": 0.112984829}


def _unit_of(header, word):
    """'Thrust (g)' / 'thrust_g' / 'thrust[kgf]' -> 'g' etc."""
    h = header.lower().replace("\u00b7", "").replace("*", "").replace(".", "")
    m = re.search(r"[\(\[]\s*([a-z ]+?)\s*[\)\]]", h)
    if m:
        return re.sub(r"[^a-z]", "", m.group(1))
    rest = h.split(word, 1)[1] if word in h else ""
    return re.sub(r"[^a-z]", "", rest)


def read_table(path, rho_default=1.225):
    """
    A test-stand table you made or copied (CSV, comma / semicolon / tab separated):

        # name: T-Motor 15x5 CF          maker + size as you would type it in the config (or put it in the file name)
        # diameter_in: 15                optional when the name has the size
        # kind: measured                 measured (default) or calculated
        # air_density: 1.20              kg/m^3 during the test (default 1.225)
        rpm, thrust (g), torque (N m)
        3000, 520, 0.052
        ...

    Columns: rpm, and thrust in N / g / kgf / lbf / ozf, and torque in N m / N mm / oz in / kgf cm (or shaft
    power in W, named 'shaft power').  Or rpm, ct, cp directly.  Electrical power (V x A) is NOT propeller power:
    give the torque.  Maker tables usually list torque; a thrust stand always does.
    Returns (meta dict, [(rpm, ct, cp), ...]).
    """
    with open(path, encoding="utf-8-sig", errors="ignore") as fh:
        text = fh.read()
    meta, body = {}, []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            m = re.match(r"#\s*([A-Za-z_ ]+?)\s*[:=]\s*(.+)$", s)
            if m:
                meta[m.group(1).strip().lower().replace(" ", "_")] = m.group(2).strip()
            continue
        body.append(line)
    if not body:
        raise ValueError(f"{os.path.basename(path)}: no table")
    dialect = csv.Sniffer().sniff(body[0], delimiters=",;\t") if any(c in body[0] for c in ",;\t") else None
    rows = list(csv.reader(io.StringIO("\n".join(body)), dialect) if dialect else
                (ln.split() for ln in body))
    header = [h.strip() for h in rows[0]]
    low = [h.lower() for h in header]

    def col(pred):
        return next((i for i, h in enumerate(low) if pred(h)), None)

    i_rpm = col(lambda h: "rpm" in h or h in ("speed", "n"))
    i_ct = col(lambda h: re.sub(r"[^a-z]", "", h) in ("ct", "ct0", "thrustcoefficient"))
    i_cp = col(lambda h: re.sub(r"[^a-z]", "", h) in ("cp", "cp0", "powercoefficient"))
    i_thr = col(lambda h: "thrust" in h and "coef" not in h and "/" not in h and "eff" not in h)
    i_tq = col(lambda h: "torque" in h)
    i_shaft = col(lambda h: "power" in h and any(w in h for w in ("shaft", "mech", "prop")))
    name = meta.get("name") or os.path.splitext(os.path.basename(path))[0].replace("_", " ")
    d_in = None
    if meta.get("diameter_in"):
        d_in = float(meta["diameter_in"])
    elif meta.get("diameter_m"):
        d_in = float(meta["diameter_m"]) / INCH
    else:
        try:
            d_in = PropSpec(name).diameter_in
        except ValueError:
            pass
    if i_rpm is None:
        raise ValueError(f"{os.path.basename(path)}: needs an rpm column")
    if d_in is None:
        raise ValueError(f"{os.path.basename(path)}: put the size in '# name:' (e.g. '# name: T-Motor 15x5') "
                         "or add '# diameter_in:'")
    D = d_in * INCH
    rho = float(meta.get("air_density") or meta.get("rho") or rho_default)
    use_coeffs = i_ct is not None and i_cp is not None
    if not use_coeffs:
        if i_thr is None:
            raise ValueError(f"{os.path.basename(path)}: needs a thrust column (or ct and cp)")
        if i_tq is None and i_shaft is None:
            raise ValueError(f"{os.path.basename(path)}: needs a torque column (or 'shaft power'); electrical power "
                             "(volts x amps) includes the motor's losses and is not the propeller's power")
        tu = _unit_of(header[i_thr], "thrust")
        if tu not in _THRUST_UNITS:
            raise ValueError(f"{os.path.basename(path)}: unknown thrust unit in '{header[i_thr]}' "
                             f"(use one of {', '.join(sorted(_THRUST_UNITS))})")
        if i_tq is not None:
            qu = _unit_of(header[i_tq], "torque")
            if qu not in _TORQUE_UNITS:
                raise ValueError(f"{os.path.basename(path)}: unknown torque unit in '{header[i_tq]}' "
                                 f"(use one of N m, N mm, oz in, kgf cm)")
    out = []
    for r in rows[1:]:
        try:
            rpm = float(r[i_rpm])
            if use_coeffs:
                ct, cp = float(r[i_ct]), float(r[i_cp])
            else:
                n = rpm / 60.0
                thrust = float(r[i_thr]) * _THRUST_UNITS[tu]
                if i_tq is not None:
                    power = float(r[i_tq]) * _TORQUE_UNITS[qu] * 2.0 * math.pi * n
                else:
                    power = float(r[i_shaft])
                ct = thrust / (rho * n * n * D ** 4)
                cp = power / (rho * n ** 3 * D ** 5)
        except (ValueError, IndexError, ZeroDivisionError):
            continue
        if rpm > 0 and ct > 0 and cp > 0 and all(map(math.isfinite, (rpm, ct, cp))):
            out.append((rpm, ct, cp))
    out.sort()
    dedup = []
    for row in out:
        if not dedup or row[0] > dedup[-1][0]:
            dedup.append(row)
    if len(dedup) < 2:
        raise ValueError(f"{os.path.basename(path)}: fewer than 2 usable rows")
    meta.update(name=name, diameter_in=d_in)
    return meta, dedup


class UserSource:
    name = "user"

    def __init__(self, folders):
        self.folders = [f for f in folders if f and os.path.isdir(f)]

    def entries(self, allow_download=True):
        out = []
        for folder in self.folders:
            for fn in sorted(os.listdir(folder)):
                path = os.path.join(folder, fn)
                if not os.path.isfile(path):
                    continue
                low = fn.lower()
                try:
                    if low.startswith("per3_") and low.endswith(".dat"):
                        e = ApcSource._index_file(path)
                    elif "_static_" in low and low.endswith(".txt"):
                        e = UiucSource.parse_name(fn)
                        if e is None:
                            continue
                        e.update(label=f"your UIUC-format file {fn}")
                    elif low.endswith((".csv", ".tsv", ".txt")):
                        meta, _ = read_table(path)
                        spec = PropSpec(meta["name"]) if _SIZE_RE.search(meta["name"]) else None
                        d_in = meta["diameter_in"]
                        e = _entry("user", "user:" + fn, spec.brand if spec else None,
                                   spec.series if spec else None, d_in, spec.pitch_in if spec else 0.0,
                                   meta.get("kind", "measured"), f"your table {fn} ({meta['name']})")
                    else:
                        continue
                except (ValueError, OSError) as err:
                    print(f"  skipping {path}: {err}", file=sys.stderr)
                    continue
                e.update(source="user", id="user:" + fn, path=path, own_kind=e["kind"])
                e["kind"] = "user" if e["kind"] in ("measured", "user") else e["kind"]
                out.append(e)
        return out

    def load(self, e):
        path, low = e["path"], os.path.basename(e["path"]).lower()
        if low.startswith("per3_"):
            from pythrust.io import read_apc
            return read_apc(path)
        if "_static_" in low and low.endswith(".txt"):
            from pythrust.io import read_uiuc_performance
            return read_uiuc_performance(e["D_in"] * INCH, static=path)
        from pythrust.propeller.table import PropellerDataPoint, TablePropeller
        meta, rows = read_table(path)
        return TablePropeller(meta["diameter_in"] * INCH,
                              {rpm: [PropellerDataPoint(j=0.0, ct=ct, cp=cp)] for rpm, ct, cp in rows})


def _apc_index_file(path):
    with open(path, encoding="latin1") as fh:
        first = fh.readline().strip()
    title = first.split("(")[0].strip() if not re.match(r"^\S+\(", first) else first.split()[0]
    m = _SIZE_RE.match(title)
    if not m:
        raise ValueError("no propeller size in the first line")
    return _entry("apc", "apc:" + title, "APC", canonical_series("APC", title[m.end():]), m.group(1), m.group(3),
                  "calculated", f"your APC file {os.path.basename(path)} ({title})")


ApcSource._index_file = staticmethod(_apc_index_file)


# -----------------------------------------------------------------------------
# Matching, comparing, choosing
# -----------------------------------------------------------------------------
def _sources(data_folders=(), offline=False):
    return [UserSource(list(data_folders)), UiucSource(), ApcSource()]


def all_entries(data_folders=(), offline=False, notes=None):
    out = []
    for s in _sources(data_folders, offline):
        try:
            out += [dict(e, _src=s) for e in s.entries(allow_download=not offline)]
        except (urllib.error.URLError, OSError, zipfile.BadZipFile) as err:
            if notes is not None:
                notes.append(f"{s.name.upper()} data could not be downloaded ({err}); it was left out")
    return out


def _size_rel(e, spec):
    dd = abs(e["D_in"] - spec.diameter_in) / spec.diameter_in
    dp = abs(e["P_in"] - spec.pitch_in) / max(spec.pitch_in, 1e-9)
    return dd, dp


def tier_of(e, spec):
    same_size = abs(e["D_in"] - spec.diameter_in) <= EXACT_TOL_IN and abs(e["P_in"] - spec.pitch_in) <= EXACT_TOL_IN
    brand_ok = spec.brand is None or e["brand"] == spec.brand
    series_ok = spec.series is None or (e["series"] or "") == spec.series \
        or (spec.only_blades and blades_of(e["series"]) == spec.blades)
    dd, dp = _size_rel(e, spec)
    if brand_ok and same_size and series_ok:
        return 0
    if brand_ok and same_size:
        return 1
    if brand_ok and series_ok and dd <= NEAR_D and dp <= NEAR_P:
        return 2
    if spec.brand is not None and same_size:
        return 3
    return None


def _source_ok(e, wanted):
    w = (wanted or "auto").lower()
    if w == "auto":
        return True
    if w == "measured":
        return e["kind"] in ("measured", "user")
    if w == "calculated":
        return e["kind"] == "calculated"
    if w in ("apc", "uiuc", "user"):
        return e["source"] == w
    return e["id"].lower() == w or e["id"].lower().endswith(":" + w)


def _rank(e, spec):
    dd, dp = _size_rel(e, spec)
    return (0 if blades_of(e["series"]) == spec.blades else 1, KIND_RANK.get(e["kind"], 3), round(dd + 0.5 * dp, 6), 0 if e.get("specimen") is None else 1, e["id"])


def static_coeffs(table, rpm):
    ct, cp = table.get_coefficients(float(rpm), 0.0)
    return float(ct), float(cp)


def compare(chosen, others):
    """Static CT and CP of each source against the chosen one, at a speed all of them were run at (if any)."""
    c_tab = chosen["_table"]
    lo, hi = c_tab.rpm_levels[0], c_tab.rpm_levels[-1]
    for o in others:
        lo, hi = max(lo, o["_table"].rpm_levels[0]), min(hi, o["_table"].rpm_levels[-1])
    common = hi >= lo
    if common:
        ref = 0.5 * (lo + hi)
    else:
        levels = c_tab.rpm_levels
        ref = levels[len(levels) // 2]
    ct0, cp0 = static_coeffs(c_tab, ref)
    rows = []
    for o in others:
        ct, cp = static_coeffs(o["_table"], ref)
        rows.append(dict(id=o["id"], label=o["label"], kind=o["kind"], ct=ct, cp=cp,
                         d_ct=ct / ct0 - 1.0, d_cp=cp / cp0 - 1.0,
                         d_power=(cp / ct ** 1.5) / (cp0 / ct0 ** 1.5) - 1.0))
    spread = max([max(abs(r["d_ct"]), abs(r["d_cp"]), abs(r["d_power"])) for r in rows], default=0.0)
    return dict(rpm=ref, common_rpm=common, ct=ct0, cp=cp0, others=rows, spread=spread)


def find_prop(text, source="auto", data_folders=(), strict=False, offline=False):
    """
    The best data for a typed propeller.  Returns (TablePropeller at the typed diameter, info dict).
    Raises LookupError_ (with the nearest propellers listed) when nothing is close enough.
    """
    spec = PropSpec(text)
    notes = []
    entries = all_entries(data_folders, offline, notes)
    if not entries:
        raise LookupError_(f"no propeller data is available for '{text}': it is downloaded the first time it is "
                           f"needed, which needs an internet connection once ({data_dir()})"
                           + (". " + "; ".join(notes) if notes else "")
                           + ". Or give the data by hand: propulsion.prop_data_dir or propulsion.prop_file.")
    tiered = []
    for e in entries:
        t = tier_of(e, spec)
        if t is not None and (not strict or t == 0):
            tiered.append((t, e))
    usable = [(t, e) for t, e in tiered if _source_ok(e, source)]
    if not usable:
        near = sorted(entries, key=lambda e: (0 if (spec.brand is None or e["brand"] == spec.brand) else 1,
                                              sum(_size_rel(e, spec))))[:6]
        lines = "\n".join(f"      {e['brand']} {e['D_in']:g}x{e['P_in']:g}{e['series'] or ''}  [{e['id']}, {e['kind']}]"
                          for e in near)
        why = f" with prop_source '{source}'" if (source or "auto") != "auto" and tiered else ""
        raise LookupError_(
            f"no data for propeller '{text}'{why}"
            + (" (exact matches only: propulsion.prop_strict is on)" if strict else "") + ".\n"
            + (("    " + "; ".join(notes) + "\n") if notes else "")
            + "    Nearest propellers in the data:\n" + lines + "\n"
            + "    Use one of them (prop: \"<maker> <size><type>\"), or give the data by hand: a test table in "
              "propulsion.prop_data_dir (see lookup.read_table), or propulsion.prop_file.")
    # version 3.6: another blade count is a bigger change than another type or a slightly different size
    def other_blades(e):
        return blades_of(e["series"]) != spec.blades
    _, best_tier = min((other_blades(e), t) for t, e in usable)
    crossed = all(other_blades(e) for _, e in usable)
    pick = sorted((e for t, e in usable if t == best_tier and other_blades(e) == crossed), key=lambda e: _rank(e, spec))
    chosen = None
    for e in pick:              # a file that cannot be fetched or read: take the next one
        try:
            e["_table"] = e["_src"].load(e)
            chosen = e
            break
        except (urllib.error.URLError, OSError, ValueError) as err:
            notes.append(f"{e['label']} could not be read ({err})")
    if chosen is None:
        raise LookupError_(f"propeller '{text}': none of its data files could be read: " + "; ".join(notes))

    # compare with every other source that has the same propeller (same tier, any source filter)
    same = [e for t, e in tiered if t == best_tier and e is not chosen
            and abs(e["D_in"] - chosen["D_in"]) <= EXACT_TOL_IN and abs(e["P_in"] - chosen["P_in"]) <= EXACT_TOL_IN
            and (e["series"] or "") == (chosen["series"] or "")]
    others = []
    for e in same:
        try:
            e["_table"] = e["_src"].load(e)
            others.append(e)
        except (urllib.error.URLError, OSError, ValueError) as err:
            notes.append(f"{e['label']} could not be read for the comparison ({err})")
    cmp_ = compare(chosen, others) if others else None

    table = chosen["_table"]
    if abs(table.diameter_m - spec.diameter_m) > 1e-9:
        table = table.scaled(spec.diameter_m)
    warnings = []
    if blades_of(chosen["series"]) != spec.blades:
        warnings.append(f"BLADE COUNT DIFFERS: '{text}' has {spec.blades} blades, the data is for "
                        f"{blades_of(chosen['series'])}. Thrust, power and max rpm can be tens of percent off; use a "
                        "propeller that has data, or your own test table (propulsion.prop_data_dir)")
    if best_tier == 1:
        warnings.append(f"no data for type '{spec.series}': used type '{chosen['series'] or '(none)'}' of the same size")
    if best_tier == 2:
        warnings.append(f"no {spec} data: used {chosen['D_in']:g}x{chosen['P_in']:g}{chosen['series'] or ''}, "
                        f"scaled to {spec.diameter_in:g} in (pitch differs by "
                        f"{100 * abs(chosen['P_in'] / spec.pitch_in - 1):.0f}%)")
    if best_tier == 3:
        warnings.append(f"no {spec.brand} data of this size: used {chosen['brand']}'s; propellers of the same size "
                        "from different makers can differ by 10-20%")
    if spec.series is None:
        types = sorted({(e["series"] or "(none)") for t, e in tiered if t == 0})
        if len(types) > 1:
            warnings.append(f"no type letters given; there are {', '.join(types)}: used "
                            f"'{chosen['series'] or '(none)'}' (add them, e.g. '{spec}{chosen['series'] or ''}')")
    if cmp_ and cmp_["spread"] > DISAGREE_WARN:
        warnings.append(f"the sources disagree by up to {100 * cmp_['spread']:.0f}%: flight time and max thrust are "
                        "uncertain by about that much")
    if chosen["kind"] == "calculated" and best_tier <= 1:
        notes.append("APC's numbers are calculated, not measured; tests usually find somewhat less thrust "
                     "and more power")
    info = dict(typed=text, spec=str(spec), tier=best_tier, tier_text=TIER_TEXT[best_tier],
                chosen=dict(id=chosen["id"], label=chosen["label"], kind=chosen.get("own_kind", chosen["kind"]),
                            source=chosen["source"], D_in=chosen["D_in"], P_in=chosen["P_in"],
                            url=chosen.get("url"), file=chosen.get("file") or chosen.get("member")),
                diameter_m=spec.diameter_m, comparison=cmp_, warnings=warnings, notes=notes,
                candidates=[dict(id=e["id"], kind=e["kind"], tier=t) for t, e in sorted(tiered, key=lambda x: x[0])][:12])
    info["summary"] = summary_line(info)
    return table, info


def summary_line(info):
    c = info["chosen"]
    kind = {"user": "your own test", "measured": "measured", "calculated": "calculated"}.get(c["kind"], c["kind"])
    s = f"'{info['typed']}' -> {c['label']} [{kind}], {info['tier_text']}"
    cm = info.get("comparison")
    if cm:
        parts = []
        for o in cm["others"]:
            parts.append(f"{o['label'].split(' (')[0]}: thrust coeff {100 * o['d_ct']:+.1f}%, power coeff "
                         f"{100 * o['d_cp']:+.1f}%, hover power for the same thrust {100 * o['d_power']:+.1f}%")
        at = f"at {cm['rpm']:.0f} rpm" if cm["common_rpm"] else f"at {cm['rpm']:.0f} rpm (no speed in common)"
        s += f".  Compared {at}: " + "; ".join(parts) + f".  Sources differ by up to {100 * cm['spread']:.0f}%"
    else:
        s += ".  No other source has this propeller"
    return s


def near_list(text, n=10, data_folders=(), offline=False):
    spec = PropSpec(text)
    entries = all_entries(data_folders, offline)
    return spec, sorted(entries, key=lambda e: (tier_of(e, spec) if tier_of(e, spec) is not None else 9,
                                                sum(_size_rel(e, spec)), KIND_RANK.get(e["kind"], 3)))[:n]


# -----------------------------------------------------------------------------
# Batteries
# -----------------------------------------------------------------------------
_CURVES = {
    # depth of discharge -> resting cell voltage; generic curves (a real cell's file is better: battery.cell_file)
    "lipo": dict(dod=[0, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, 1.0],
                 ocv=[4.20, 4.15, 4.11, 4.02, 3.95, 3.87, 3.84, 3.80, 3.77, 3.73, 3.69, 3.61, 3.27],
                 cutoff=3.3, charge=4.2, mohm_ah=15.0, wh_per_kg=150.0, c_default=25.0),
    "liion": dict(dod=[0, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, 1.0],
                  ocv=[4.18, 4.11, 4.06, 3.97, 3.88, 3.80, 3.73, 3.66, 3.60, 3.53, 3.42, 3.30, 2.90],
                  cutoff=2.8, charge=4.2, mohm_ah=60.0, wh_per_kg=200.0, c_default=8.0),
}
_R_SHAPE = [1.0, 1.0, 1.0, 1.0, 1.0, 1.02, 1.04, 1.07, 1.12, 1.2, 1.35, 1.55, 2.0]


def parse_pack(text):
    """
    '6S 5000mAh 50C 750g' / '6S2P 10000mAh 25C LiPo 1.3kg' / '6S4P 16800mAh 21700 Li-ion 80A 1.7kg'.
    The capacity is the pack's (as on the label).  Returns a dict.
    """
    s = str(text)
    low = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s.lower())      # "10,000mAh"
    m = re.search(r"(\d+)\s*s\s*(?:(\d+)\s*p)?(?![a-z])", low)
    if not m:
        raise ValueError(f"battery '{text}': give the cell count, e.g. '6S' or '6S2P'")
    series, parallel = int(m.group(1)), int(m.group(2) or 1)
    cap = re.search(r"(\d+(?:\.\d+)?)\s*(mah|ah)\b", low)
    if not cap:
        raise ValueError(f"battery '{text}': give the capacity, e.g. '5000mAh'")
    cap_ah = float(cap.group(1)) / (1000.0 if cap.group(2) == "mah" else 1.0)
    per_cell = bool(re.search(r"(mah|ah)\s*(/|per)\s*cell", low))
    pack_ah = cap_ah * parallel if per_cell else cap_ah
    c_m = re.search(r"(\d+(?:\.\d+)?)\s*c\b", low)
    # "35-70C", "60C/120C": continuous and burst rating; the lower one is what the pack can hold (version 3.6)
    c_2 = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)\s*c?\s*[-/~\u2013]\s*(\d+(?:\.\d+)?)\s*c\b", low)
    c_rating = min(float(c_2.group(1)), float(c_2.group(2))) if c_2 else (float(c_m.group(1)) if c_m else None)
    a_m = re.search(r"(\d+(?:\.\d+)?)\s*a\b(?!h)", low)
    w_m = re.search(r"(\d+(?:\.\d+)?)\s*(kg|g)\b", low)
    chem = "liion" if re.search(r"li-?ion|18650|21700|26650|4680|nmc|molicel|samsung|sony|lg\b", low) else "lipo"
    lihv = bool(re.search(r"lihv|hv\b", low))
    return dict(text=s, series=series, parallel=parallel, capacity_ah=pack_ah, cell_ah=pack_ah / parallel,
                c_rating=c_rating, max_current=float(a_m.group(1)) if a_m else None,
                mass_kg=(float(w_m.group(1)) * (1.0 if w_m.group(2) == "kg" else 1e-3)) if w_m else None,
                chemistry=chem, lihv=lihv)


def pack_cell(p, cell_resistance=None):
    """PyThrust RateMapBattery arguments for a parsed pack, and notes on what was assumed."""
    cv = _CURVES[p["chemistry"]]
    notes = []
    ocv = list(cv["ocv"])
    charge = cv["charge"]
    if p["lihv"]:
        ocv = [v + 0.15 * (1.0 - d) for v, d in zip(ocv, cv["dod"])]
        charge = 4.35
    if cell_resistance is None:
        r0 = cv["mohm_ah"] / p["cell_ah"] * 1e-3
        notes.append(f"internal resistance estimated at {1000 * r0:.1f} mOhm per cell (typical "
                     f"{'LiPo' if p['chemistry'] == 'lipo' else 'Li-ion'} of this capacity; set "
                     "battery.cell_resistance from a measurement for better sag numbers)")
    else:
        r0 = float(cell_resistance)
    if p["c_rating"] is not None and p["max_current"] is not None \
            and p["max_current"] < p["c_rating"] * p["cell_ah"] * p["parallel"]:
        i_cell = p["max_current"] / p["parallel"]
        notes.append(f"current limit {p['max_current']:g} A from the label (lower than its {p['c_rating']:g}C)")
    elif p["c_rating"] is not None:
        i_cell = p["c_rating"] * p["cell_ah"]
        notes.append(f"current limit {i_cell * p['parallel']:.0f} A from the label's {p['c_rating']:g}C "
                     "(labels are often optimistic)")
    elif p["max_current"] is not None:
        i_cell = p["max_current"] / p["parallel"]
    else:
        i_cell = cv["c_default"] * p["cell_ah"]
        notes.append(f"no C rating or current limit given: assumed {cv['c_default']:g}C "
                     f"({i_cell * p['parallel']:.0f} A)")
    notes.append(f"generic {'LiHV' if p['lihv'] else ('LiPo' if p['chemistry'] == 'lipo' else 'Li-ion')} "
                 "discharge curve (a cell file with measured curves is better: battery.cell_file)")
    return dict(name=f"{p['text']}", source="drone-opt generic curve", capacity_ah=p["cell_ah"],
                cutoff_voltage_v=cv["cutoff"], charge_voltage_v=charge, max_current_a=i_cell,
                series=p["series"], parallel=p["parallel"], dod=list(cv["dod"]), ocv_v=ocv,
                resistance_ohm=[r0 * f for f in _R_SHAPE]), notes


def pack_energy_wh(p):
    kw, _ = pack_cell(p, cell_resistance=0.0)
    ocv, dod = kw["ocv_v"], kw["dod"]
    e = sum(0.5 * (ocv[i] + ocv[i + 1]) * (dod[i + 1] - dod[i]) for i in range(len(ocv) - 1))
    return e * p["series"] * p["capacity_ah"]


# -----------------------------------------------------------------------------
# Motors
# -----------------------------------------------------------------------------
def estimate_motor(p, pack_voltage):
    """
    Fill a missing winding resistance / no-load current from typical outrunner ratios: copper loss about 15 % of
    the input power at the max current, no-load current about 2.5 % of the max current.  Returns (p, notes).
    """
    p = dict(p)
    notes = []
    if p.get("motor_file"):
        return p, notes
    missing = [k for k in ("motor_resistance", "motor_no_load_current") if p.get(k) is None]
    if not missing:
        return p, notes
    if p.get("motor_kv") is None:
        return p, notes
    i_max = p.get("motor_max_current")
    if i_max is None:
        raise ValueError("propulsion: motor_resistance / motor_no_load_current are not given; they can be estimated "
                         "from motor_max_current (on every motor listing), so give that, or the two values")
    if p.get("motor_resistance") is None:
        # a motor's resistance does not change with the battery: use the voltage the motor is sold for, if given
        pack_voltage = p.get("motor_rated_voltage") or pack_voltage
        p["motor_resistance"] = 0.15 * float(pack_voltage) / float(i_max)
        notes.append(f"motor resistance estimated at {1000 * p['motor_resistance']:.0f} mOhm (typical for "
                     f"{float(i_max):g} A at {float(pack_voltage):.1f} V; the data sheet value is better)")
    if p.get("motor_no_load_current") is None:
        p["motor_no_load_current"] = max(0.1, 0.025 * float(i_max))
        notes.append(f"motor no-load current estimated at {p['motor_no_load_current']:.2f} A "
                     "(the data sheet value is better)")
    return p, notes


# -----------------------------------------------------------------------------
# Command line
# -----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Find propeller data from the name on the propeller; parse battery labels.")
    ap.add_argument("prop", nargs="?", help='e.g. "APC 13x6.5E"')
    ap.add_argument("--source", default="auto", help="auto, measured, calculated, apc, uiuc, user, or an id")
    ap.add_argument("--dir", action="append", default=[], help="folder with your own test tables (repeatable)")
    ap.add_argument("--near", type=int, default=0, help="list the N nearest propellers instead")
    ap.add_argument("--strict", action="store_true", help="exact matches only")
    ap.add_argument("--offline", action="store_true", help="use only what is already downloaded")
    ap.add_argument("--pack", help='battery label, e.g. "6S 5000mAh 50C 750g"')
    ap.add_argument("--update", action="store_true", help="download the APC and UIUC indexes again")
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    a = ap.parse_args(argv)
    if a.update:
        print(f"data folder: {data_dir()}")
        print(f"UIUC: {len(UiucSource().update())} static tests")
        print(f"APC: {len(ApcSource().update())} propellers")
    if a.pack:
        p = parse_pack(a.pack)
        kw, notes = pack_cell(p)
        print(f"{a.pack}: {p['series']}S{p['parallel']}P {p['chemistry']}{' HV' if p['lihv'] else ''}, "
              f"{p['capacity_ah']:.2f} Ah, about {pack_energy_wh(p):.0f} Wh, "
              f"current limit {kw['max_current_a'] * p['parallel']:.0f} A, "
              + (f"{1000 * p['mass_kg']:.0f} g" if p["mass_kg"] else "weight not given"))
        for n in notes:
            print("  - " + n)
    if a.prop and a.near:
        spec, rows = near_list(a.prop, a.near, a.dir, a.offline)
        print(f"nearest to {spec}:")
        for e in rows:
            print(f"  {e['brand']} {e['D_in']:g}x{e['P_in']:g}{e['series'] or '':<6} {e['kind']:<10} {e['id']}")
    elif a.prop:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        try:
            table, info = find_prop(a.prop, a.source, a.dir, a.strict, a.offline)
        except LookupError_ as err:
            print(err)
            return 1
        if a.json:
            print(json.dumps(info, indent=1))
            return 0
        print(info["summary"])
        cm = info["comparison"]
        if cm:
            print(f"\n  static coefficients at {cm['rpm']:.0f} rpm:")
            print(f"    {'CT':>7} {'CP':>7}  source")
            print(f"    {cm['ct']:7.4f} {cm['cp']:7.4f}  {info['chosen']['label']}  <- used")
            for o in cm["others"]:
                print(f"    {o['ct']:7.4f} {o['cp']:7.4f}  {o['label']}")
        for w in info["warnings"]:
            print("  warning: " + w)
        for n in info["notes"]:
            print("  note: " + n)
    if not (a.prop or a.pack or a.update):
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
