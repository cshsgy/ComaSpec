#!/usr/bin/env python3
"""Cut one 10-minute MIRO nadir observation of 67P out of the Level-4 archive.

Lee et al. (2015, A&A 583, A5) fit the H2(16)O 556.936 GHz line integrated over 10 min.
This script co-adds the folded CTS spectra of band 0 (H2_16O) whose record start falls in
[START, START + 10 min), averages the submm and mm continuum samples taken during those
records, averages the observing geometry, and writes everything to one small npz file.

Inputs (PDS data set RO-C-MIRO-4-PRL-67P-V2.0, day 2014-217):
    MIRO_4_CTSFOLDED_2014217.DAT/.LBL   folded CTS spectra, continuum removed, + geometry
    MIRO_4_SUBMM1S_2014217.DAT/.LBL     1-s submm continuum (same receiver and beam as CTS)
    MIRO_4_MM1S_2014217.DAT/.LBL        1-s mm continuum (other receiver, wider beam)
    LABEL/*.FMT, ERRATA.txt

Usage:
    python prepare_data.py [--l4 DIR] [--start 2014-08-07T10:00:00]
"""

import argparse
import datetime as dt
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_L4 = "/data/jihenghu/miro/L4_PRLv2"
BIN = 600.0           # s, 10 min as in Lee et al. (2015)
MATCH = 32.0          # s, continuum samples this close to a CTS record start belong to it
FILL = -999.0
EPOCH = dt.datetime(1970, 1, 1)
GEOMETRY = ["DIST", "RH", "VLOS", "VRAD", "SCENE_R", "SCENE_LAT", "SCENE_LON", "EMI_ANG",
            "SCENE_SOL_INC_ANGLE", "PHASE_ANG", "LOCAL_SOLHA", "BS_Z_ANG"]

# ---------------------------------------------------------------- PDS table reader
_KV = re.compile(r"^\s*(\^?[A-Z_0-9]+)\s*=\s*(.+?)\s*$")


def read_label(path):
    out = {}
    for line in open(path, errors="replace"):
        m = _KV.match(line)
        if m and m.group(1) in ("ROWS", "ROW_BYTES", "^STRUCTURE"):
            out[m.group(1)] = m.group(2).strip().strip('"')
    return out


def read_columns(path):
    cols, cur = [], None
    for line in open(path, errors="replace"):
        s = line.strip()
        if s.startswith("OBJECT") and s.endswith("COLUMN"):
            cur = {}
        elif s.startswith("END_OBJECT") and cur is not None:
            cols.append(cur)
            cur = None
        elif cur is not None:
            m = _KV.match(line)
            if m and m.group(1) in ("NAME", "DATA_TYPE", "START_BYTE", "BYTES", "ITEMS", "ITEM_BYTES"):
                v = m.group(2).strip().strip('"')
                cur[m.group(1)] = int(v) if v.isdigit() else v
    return cols


def numpy_type(kind, nbytes):
    if kind in ("PC_REAL", "IEEE_REAL", "LSB_REAL"):
        return {4: "<f4", 8: "<f8"}[nbytes]
    if kind == "LSB_UNSIGNED_INTEGER":
        return {1: "u1", 2: "<u2", 4: "<u4", 8: "<u8"}[nbytes]
    if kind in ("LSB_INTEGER", "INTEGER"):
        return {1: "i1", 2: "<i2", 4: "<i4", 8: "<i8"}[nbytes]
    return "S%d" % nbytes


def load_table(l4, name):
    dat = os.path.join(l4, name + ".DAT")
    lbl = read_label(os.path.join(l4, name + ".LBL"))
    names, formats, offsets = [], [], []
    for c in read_columns(os.path.join(l4, "LABEL", lbl["^STRUCTURE"])):
        n = c.get("ITEMS")
        item = c.get("ITEM_BYTES", c["BYTES"] // n if n else c["BYTES"])
        base = numpy_type(c["DATA_TYPE"], item)
        names.append(c["NAME"])
        formats.append((base, (n,)) if n else base)
        offsets.append(c["START_BYTE"] - 1)
    dtype = np.dtype({"names": names, "formats": formats, "offsets": offsets,
                      "itemsize": int(lbl["ROW_BYTES"])})
    assert os.path.getsize(dat) // dtype.itemsize == int(lbl["ROWS"])
    return np.memmap(dat, dtype=dtype, mode="r")


def errata_windows(l4, receiver):
    """Bad-pointing time ranges the PDS ERRATA file lists for `receiver` ('submm' or 'mm')."""
    rows, grab = [], False
    pat = re.compile(r"^(\d{4}-\d{2}-\d{2}T[\d:.]+Z)\s+(\d{4}-\d{2}-\d{2}T[\d:.]+Z)")
    for line in open(os.path.join(l4, "ERRATA.txt"), errors="replace"):
        if "relevant time ranges" in line:
            grab = ("MIRO %s data set" % receiver) in line
            continue
        if grab:
            m = pat.match(line.strip())
            if m:
                rows.append(m.groups())
            elif rows:
                grab = False
    sec = lambda s: (dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%S.%fZ") - EPOCH).total_seconds()
    return [(sec(a), sec(b)) for a, b in rows]


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--l4", default=DEFAULT_L4, help="directory of the L4 PDS volume")
    ap.add_argument("--start", default="2014-08-07T10:00:00", help="bin start, UTC")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    start = dt.datetime.strptime(args.start, "%Y-%m-%dT%H:%M:%S")
    t0 = (start - EPOCH).total_seconds()
    t1 = t0 + BIN
    out = args.out or os.path.join(HERE, "miro_%s_h2o.npz" % start.strftime("%Y%m%dT%H%M"))

    cts = load_table(args.l4, "MIRO_4_CTSFOLDED_2014217")
    t = np.asarray(cts["TIME"], float)
    rec = np.flatnonzero((t >= t0) & (t < t1))
    if rec.size == 0:
        raise SystemExit("no CTS records in the window")

    # band 0 spectra, interpolated onto the velocity axis of the first record and co-added
    velocity = np.asarray(cts[rec[0]]["b0_velocity"], float)
    spectra = np.full((rec.size, velocity.size), np.nan)
    for k, i in enumerate(rec):
        d = np.array(cts[i]["b0_d"], float)
        d[d <= FILL + 1e-6] = np.nan
        spectra[k] = np.interp(velocity, np.asarray(cts[i]["b0_velocity"], float), d,
                               left=np.nan, right=np.nan)
    n_chan = np.sum(np.isfinite(spectra), axis=0)
    ta = np.nanmean(spectra, axis=0)

    # continuum samples taken during the CTS records of the window
    continuum = {}
    for receiver, table in (("submm", "MIRO_4_SUBMM1S_2014217"), ("mm", "MIRO_4_MM1S_2014217")):
        tab = load_table(args.l4, table)
        ts = np.asarray(tab["TIME"], float)
        sl = slice(np.searchsorted(ts, t0), np.searchsorted(ts, t1))
        tt, aa = ts[sl], np.asarray(tab["TA_Avg"], float)[sl]
        near = np.min(np.abs(tt[:, None] - t[rec][None, :]), axis=1) <= MATCH
        good = near & (aa > FILL + 1e-6)
        continuum[receiver] = (aa[good].mean(), aa[good].std(ddof=1), int(good.sum()))

    geometry = {}
    for k in GEOMETRY:
        v = np.asarray(cts[k], float)[rec]
        v = v[v > FILL + 1e-6]
        geometry[k] = float(v.mean()) if k not in ("SCENE_LON", "LOCAL_SOLHA") else \
            float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(
                v * (15.0 if k == "LOCAL_SOLHA" else 1.0)))))) / (15.0 if k == "LOCAL_SOLHA" else 1.0))
    on_nucleus = float(np.mean(np.asarray(cts["FOUND_INTERSECTION"], float)[rec]))
    errata = {r: float(np.mean([any(a < x <= b for a, b in errata_windows(args.l4, r)) for x in t[rec]]))
              for r in ("submm", "mm")}

    utc = lambda s: (EPOCH + dt.timedelta(seconds=float(s))).strftime("%Y-%m-%dT%H:%M:%SZ")
    meta = {
        "source": "PDS data set RO-C-MIRO-4-PRL-67P-V2.0, MIRO_4_CTSFOLDED/SUBMM1S/MM1S_2014217",
        "target": "67P/Churyumov-Gerasimenko",
        "line": "o-H2O 1_10-1_01, 556.936 GHz, CTS band 0",
        "window_utc": [utc(t0), utc(t1)],
        "records": int(rec.size),
        "record_start_utc": [utc(x) for x in t[rec]],
        "beam_on_nucleus_fraction": on_nucleus,
        "errata_fraction": errata,
        "continuum_submm_K": continuum["submm"][:2],
        "continuum_mm_K": continuum["mm"][:2],
        "continuum_samples": {"submm": continuum["submm"][2], "mm": continuum["mm"][2]},
        "geometry_mean": geometry,
        "units": {"velocity": "km/s, positive = receding", "ta": "K, antenna temperature, continuum removed",
                  "DIST": "km", "RH": "AU", "VLOS": "km/s", "VRAD": "km/s", "SCENE_R": "km",
                  "angles": "deg", "LOCAL_SOLHA": "h"},
        "created_by": "prepare_data.py",
    }
    np.savez_compressed(out, velocity=velocity, ta=ta, ta_records=spectra, n_chan=n_chan,
                        record_time=t[rec], meta=json.dumps(meta))
    with open(out[:-4] + ".json", "w") as f:
        json.dump(meta, f, indent=2)
    print("%s: %d records, %d channels, %.3f km/s each" % (os.path.basename(out), rec.size, velocity.size,
                                                           abs(np.diff(velocity)).mean()))
    print("continuum submm %.1f K, mm %.1f K; DIST %.1f km, r_h %.3f AU; on nucleus %.2f; errata %s"
          % (continuum["submm"][0], continuum["mm"][0], geometry["DIST"], geometry["RH"], on_nucleus, errata))


if __name__ == "__main__":
    main()
