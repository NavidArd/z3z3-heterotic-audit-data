"""
ROUTE 1 (primary, authoritative) of the hypercharge re-extraction.

Parses, per model, the raw orbifolder print-out produced by
scripts/run_orbifolder_hypercharge.sh, i.e.
    data/orbifolder_output/<MODEL>/out_hyper.txt
and turns the tool's own output into an exact, checked hypercharge record:

  * `U(1) generators`      -> the eight (or nine) 16-vectors t_m of TestConfig1
  * `Hypercharge generator`-> the tool's own t_Y (from CAnalyseModel::
                              SM_GetHypercharges, SU(5)-normalised and filtered
                              on Green-Schwarz orthogonality at
                              canalysemodel.cpp:2963)
  * `SU(5) origin`         -> the four SU(5) simple roots
  * the `SMConfig` spectrum-> per-state SM rep and hypercharge, from which the
                              net (Q, u^c, d^c, L, e^c) chirality is read

and then derives  alpha  with  t_Y = sum_m alpha_m t_m  (exact), which is the
object the filters consume (Y = alpha. q).

VERIFICATION BATTERY [ref] S5.21 -- every defining condition, not one):
  V1  t_Y is exactly in span{t_m}                        (alpha exists, exact)
  V2  Y_f = alpha. q_f  equals  p_f. t_Y  for EVERY labelled field of the
      raw catalogue block                                 (~500 checks/model)
  V3  k_Y = 2 t_Y. t_Y = 5/3                             (SU(5) normalisation)
  V4  t_Y. t_1 = 0                                       (GS orthogonality)
  V5  Tr Y = 0, dimension-weighted over the left-chiral summary block
  V6  Tr Y^3 = 0
  V7  Tr Y T(G)^2 = 0 for every non-abelian factor G
  V8  net (Q, u^c, d^c, L, e^c) from the tool's own SMConfig print
  V9  the SM hypercharge values are exactly reproduced on the SMConfig states
  V10 END-TO-END CLOSURE: the tool's entire SMConfig (c3, c2, Y) multiplicity
      table is rebuilt from the TestConfig1 summary block under the derived
      alpha (the hidden gauge group is fully broken in SMConfig, so a multiplet
      contributes mult x prod|rep_hidden|) and must match it EXACTLY.  This also
      returns, independently, WHICH factor positions are the observable
      SU(3)_c x SU(2)_L.

Sign convention: t_Y is defined up to the global sign Y -> -Y and the colour
orientation 3 <-> 3bar; both are scanned and fixed by net Q >= 0 (the
referee-5 S5 convention).  Both choices are recorded per model.

Usage:  python scripts/route1_extract.py
Writes: data/route1_hypercharge.json
"""

import json
import os
import re
from collections import defaultdict
from fractions import Fraction as F

from exact_linalg import dot
from parse_catalog import parse_catalog, dim

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, HERE)
from _pkg import PKG as ROOT, dir_path, out_path
OUTDIR = dir_path("catalogue/orbifolder_output")
OUTJSON = out_path("route1_hypercharge.json")

VEC16 = re.compile(r"^\(([^)]*)\),\s*\(([^)]*)\)\s*$")
SMROW = re.compile(
    r"^\s*(\d+)\s*\(\s*(-?\d+),\s*(-?\d+)\)_([lr])\s+U\(1\)\s*:\s*\(([^)]*)\)")

def T_R(N, d):
    """Dynkin index T(R) of the SU(N) irrep of dimension d, with T(fund) = 1/2.

    Keyed on (N, d), never on d alone: the SU(4) sextet has T = 1 while the
    SU(6) fundamental of the same dimension has T = 1/2 [ref] S5.9/S5.10 --
    the sextet arithmetic that `beta_coefficients.json` encodes: MSSM33's SU(4)
    with 64 fundamentals and 18 sextets gives Sum T_R n = 64/2 + 18 = 50).
    """
    from math import comb
    if d == 1:
        return F(0)
    if d == N * N - 1:
        return F(N)                          # adjoint
    if d == N * (N + 1) // 2:
        return F(N + 2, 2)                   # rank-2 symmetric
    for k in range(1, N):                    # rank-k antisymmetric
        if d == comb(N, k):
            # T(Lambda^k) = C(N-2, k-1)/2  (T(fund) = 1/2)
            return F(comb(N - 2, k - 1), 2)
    return None


def _f16(m):
    v = [F(x.strip()) for x in m.group(1).split(",")] + \
        [F(x.strip()) for x in m.group(2).split(",")]
    assert len(v) == 16
    return v


def parse_out(path):
    """Parse one out_hyper.txt.  Returns a dict of raw tool output."""
    txt = open(path, encoding="utf-8", errors="replace").read()
    lines = txt.split("\n")
    rec = {"gens": [], "t_Y": None, "su5_origin": [], "sm_states": [],
           "sm_banner": None, "analyze_ok": False, "note": []}
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("U(1) generators:"):
            i += 1
            while i < len(lines):
                m = VEC16.match(lines[i].strip())
                if not m:
                    break
                rec["gens"].append(_f16(m))
                i += 1
            continue
        if s.startswith("Hypercharge generator:"):
            m = VEC16.match(lines[i + 1].strip())
            if m:
                rec["t_Y"] = _f16(m)
            i += 2
            continue
        if s.startswith("SU(5) origin:"):
            i += 1
            while i < len(lines):
                m = VEC16.match(lines[i].strip())
                if not m:
                    break
                rec["su5_origin"].append(_f16(m))
                i += 1
            continue
        if 'Gauge group in vev-configuration "SMConfig' in s:
            rec["sm_banner"] = s
            rec["analyze_ok"] = True
            i += 1
            continue
        if rec["analyze_ok"]:
            m = SMROW.match(lines[i])
            if m:
                rec["sm_states"].append(dict(
                    mult=int(m.group(1)), c3=int(m.group(2)), c2=int(m.group(3)),
                    chir=m.group(4), Y=F(m.group(5).strip())))
        i += 1
    if "vev-configuration identified" not in txt:
        rec["note"].append("no SMConfig identified by the tool")
    return rec


def alpha_from_tY(t_Y, gens):
    """Exact alpha with t_Y = sum_m alpha_m t_m.  Gram need not be diagonal."""
    n = len(gens)
    A = [[dot(gens[m], gens[p]) for m in range(n)] for p in range(n)]
    b = [dot(t_Y, gens[p]) for p in range(n)]
    from exact_linalg import solve_affine
    ok, part, ker = solve_affine(A, b, n=n)
    if not ok:
        return None
    rec = [sum(part[m] * gens[m][j] for m in range(n)) for j in range(16)]
    if rec != list(t_Y):
        return None
    return part


# ---- the Standard Model targets, from canalysemodel.cpp:3023-3030 -----------
SM_TARGETS = {"Q": (3, 2, F(1, 6)), "uc": (-3, 1, F(-2, 3)),
              "dc": (-3, 1, F(1, 3)), "L": (1, 2, F(-1, 2)),
              "ec": (1, 1, F(1))}


def sm_nets(states, sY=1, sC=1):
    """Net chirality of the five SM species from the tool's SMConfig print.

    `states` are the printed left-chiral multiplets (c3, c2, Y, mult).  TWO
    global relabellings are free and independent (referee-5 S5): `sY` = +-1 is
    the choice of sign of the U(1)_Y generator, and `sC` = +-1 is the outer
    automorphism of the observable SU(3) (which weight is called 3 rather than
    3bar).  All four combinations are scanned by the caller and the orientation
    with net Q >= 0 is reported.  The tool prints whichever it happened to
    construct -- e.g. MSSM58's `q_1 - q_3` are printed as (3,2) at Y = -1/6.

    NOTE this is bookkeeping on the tool's SMConfig listing only.  The sign of
    the alpha handed to the filters is fixed separately by V11, because
    `prefilter.identify_roles` parametrises the two Z2s by a SINGLE sigma and
    can only express Y = +sign(c3)/6.

    A state contributes +mult to a species when its oriented (c3, c2, Y) matches
    the species target and -mult when it matches the conjugate.  [ref] S5.9:
    the conjugate of a colour singlet is a colour singlet (c3 = 1 is
    self-conjugate) and SU(2) doublets are pseudo-real, so the conjugate
    structure is (c3 -> -c3 unless |c3| = 1, c2, -Y).
    """
    net = {k: 0 for k in SM_TARGETS}
    for st in states:
        Y = sY * st["Y"]
        c3s = sC * st["c3"] if abs(st["c3"]) != 1 else st["c3"]
        for k, (c3, c2, y) in SM_TARGETS.items():
            c3b = -c3 if abs(c3) != 1 else c3
            if c3s == c3 and st["c2"] == c2 and Y == y:
                net[k] += st["mult"]
            elif c3s == c3b and st["c2"] == c2 and Y == -y:
                net[k] -= st["mult"]
    return net


def main():
    cat = parse_catalog()
    out = {}
    models = sorted(os.listdir(OUTDIR), key=lambda s: (len(s), s))
    for M in models:
        path = os.path.join(OUTDIR, M, "out_hyper.txt")
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            continue
        tool = parse_out(path)
        c = cat[M]
        n_u1 = c["n_u1"]
        r = {"model": M, "status": None, "checks": {}, "notes": list(tool["note"]),
             "gauge_banner": c["gauge_banner"], "factors": c["factors"],
             "n_u1": n_u1, "tr_Q_anom": c["tr_Q_anom"],
             "n_generators_printed": len(tool["gens"]),
             "su5_origin": [[str(x) for x in v] for v in tool["su5_origin"]]}

        if tool["t_Y"] is None:
            r["status"] = "OBSTRUCTED_no_hypercharge_printed"
            out[M] = r
            continue
        if len(tool["gens"]) != n_u1:
            r["notes"].append("printed %d generators, banner says %d U(1)s"
                              % (len(tool["gens"]), n_u1))

        gens = tool["gens"]
        tY = tool["t_Y"]

        # ---- orientation -----------------------------------------------------
        # t_Y is defined up to the global sign Y -> -Y, and the colour label
        # 3 <-> 3bar is separately free (referee-5 S5).  The two are NOT
        # independent for the downstream consumer: `prefilter.identify_roles`
        # parametrises them by a single sigma with quark doublets at
        # (sigma*3, 2)_{sigma/6}, i.e. it can only express Y = +sign(c3)/6.  The
        # sign of alpha is therefore fixed here by exactly that condition,
        # evaluated on the left-chiral hidden-singlet colour doublets of the
        # SUMMARY block; the residual 3 <-> 3bar freedom is left to prefilter's
        # own sigma scan.  (Choosing the sign by "net Q >= 0" instead would put
        # some models in the (sY, sC) quadrant prefilter cannot express, and
        # their quark doublets would silently vanish from the role census.)
        summary = [s for s in c["summary"] if s["chir"] == "l"]
        alpha0 = alpha_from_tY(tY, gens)
        r["checks"]["V1_tY_in_span_t_m"] = alpha0 is not None
        if alpha0 is None:
            r["status"] = "OBSTRUCTED_tY_not_in_span_of_printed_generators"
            out[M] = r
            continue

        # observable factor positions, from the orientation-blind SMConfig
        # closure (V10 below re-derives and re-checks them)
        obs = None
        nf = len(c["factors"])
        printed_tbl = defaultdict(int)
        for st in tool["sm_states"]:
            printed_tbl[(st["c3"], st["c2"], st["Y"])] += st["mult"]
        for a3 in range(nf):
            for a2 in range(nf):
                if a3 == a2 or c["factors"][a3] != 3 or c["factors"][a2] != 2:
                    continue
                for sy in (1, -1):
                    tbl = defaultdict(int)
                    for s in summary:
                        hid = 1
                        for k, d in enumerate(s["rep"]):
                            if k not in (a3, a2):
                                hid *= abs(d)
                        c3 = s["rep"][a3] if abs(s["rep"][a3]) != 1 else 1
                        tbl[(c3, abs(s["rep"][a2]), sy * dot(alpha0, s["q"]))] \
                            += s["mult"] * hid
                    if dict(tbl) == dict(printed_tbl):
                        obs = (a3, a2)
                        break
                if obs:
                    break
            if obs:
                break
        r["observable_positions_from_SMConfig_closure"] = list(obs) if obs else None
        r["checks"]["V10_SMConfig_table_rebuilt"] = obs is not None

        flip, unanimous = 1, None
        if obs:
            p3, p2 = obs
            qrows = [s for s in summary
                     if abs(s["rep"][p3]) == 3 and abs(s["rep"][p2]) == 2
                     and all(abs(d) == 1 for k, d in enumerate(s["rep"])
                             if k not in (p3, p2))]
            score = {}
            for sy in (1, -1):
                score[sy] = sum(s["mult"] for s in qrows
                                if sy * dot(alpha0, s["q"])
                                == F(1 if s["rep"][p3] > 0 else -1, 6))
            tot = sum(s["mult"] for s in qrows)
            flip = 1 if score[1] >= score[-1] else -1
            unanimous = (score[flip] == tot and tot > 0)
            r["quark_doublet_orientation_score"] = {str(k): v
                                                    for k, v in score.items()}
            r["quark_doublet_rows_total"] = tot
            if not unanimous:
                r["notes"].append(
                    "colour doublets do not all satisfy Y = sign(c3)/6 "
                    "(%d of %d at the chosen sign) — exotic colour doublets "
                    "present" % (score[flip], tot))
        r["checks"]["V11_quark_doublets_Y_equals_sign_c3_over_6"] = bool(unanimous)
        tY = [flip * x for x in tY]
        r["flip_applied"] = flip

        alpha = [flip * x for x in alpha0]
        r["alpha"] = [str(x) for x in alpha]
        r["alpha_float"] = [float(x) for x in alpha]
        r["t_Y"] = [str(x) for x in tY]

        # V2 : per-field agreement  alpha.q  ==  p.t_Y   (every labelled field)
        qof = {f["label"]: f["q"] for f in c["fields"]}
        n_ok = n_bad = 0
        for lab, ws in c["weights"].items():
            if lab not in qof:
                continue
            ya = dot(alpha, qof[lab])
            for p in ws:
                if dot(p, tY) == ya:
                    n_ok += 1
                else:
                    n_bad += 1
        r["checks"]["V2_field_level_agreement"] = (n_bad == 0 and n_ok > 0)
        r["checks"]["V2_counts"] = [n_ok, n_bad]

        # V3 : SU(5) normalisation
        tt = dot(tY, tY)
        r["t_Y_sq"] = str(tt)
        r["k_Y"] = str(2 * tt)
        r["checks"]["V3_kY_is_5_over_3"] = (2 * tt == F(5, 3))

        # V4 : GS orthogonality against every U(1) whose Tr Q != 0
        trQ = [sum(F(s["mult"] * dim(s["rep"])) * s["q"][m] for s in summary)
               for m in range(n_u1)]
        anom = [m for m in range(n_u1) if trQ[m] != 0]
        r["anomalous_u1_indices"] = [m + 1 for m in anom]
        r["checks"]["V4_tY_dot_t_anom_zero"] = all(dot(tY, gens[m]) == 0
                                                   for m in anom)
        r["t_Y_dot_t_m"] = [str(dot(tY, gens[m])) for m in range(n_u1)]

        # V5 / V6 : Tr Y and Tr Y^3, dimension-weighted over the left-chiral half
        trY = sum(F(s["mult"] * dim(s["rep"])) * dot(alpha, s["q"]) for s in summary)
        trY3 = sum(F(s["mult"] * dim(s["rep"])) * dot(alpha, s["q"]) ** 3
                   for s in summary)
        r["Tr_Y"] = str(trY)
        r["Tr_Y3"] = str(trY3)
        r["checks"]["V5_TrY_zero"] = (trY == 0)
        r["checks"]["V6_TrY3_zero"] = (trY3 == 0)

        # V7 : mixed  Tr Y T(G)^2  for every non-abelian factor
        mixed = {}
        for idx, N in enumerate(c["factors"]):
            tot = F(0)
            for s in summary:
                d = abs(s["rep"][idx])
                if d == 1:
                    continue
                t = T_R(N, d)
                if t is None:
                    tot = None
                    break
                cross = s["mult"] * (dim(s["rep"]) // d)
                tot += F(cross) * dot(alpha, s["q"]) * t
            mixed["G%d_SU(%d)" % (idx + 1, N)] = (str(tot) if tot is not None
                                                  else "unknown_T_R")
        r["Tr_Y_TG2"] = mixed
        r["checks"]["V7_mixed_zero"] = all(v == "0" for v in mixed.values())

        # V8 : net SM chirality from the tool's own SMConfig print
        if tool["analyze_ok"]:
            # the residual 3 <-> 3bar label freedom is scanned here, exactly as
            # prefilter scans its sigma; report the orientation with net Q >= 0
            combos = [(a, b) for a in (1, -1) for b in (1, -1)]
            sYc, sC = max(combos, key=lambda o: (sm_nets(tool["sm_states"], *o)["Q"],
                                                 sm_nets(tool["sm_states"], *o)["ec"]))
            r["smconfig_orientation_applied"] = [sYc, sC]
            net = sm_nets(tool["sm_states"], sYc, sC)
            r["sm_net"] = net
            r["checks"]["V8_net_three_generations"] = (
                [net[k] for k in ("Q", "uc", "dc", "L", "ec")] == [3, 3, 3, 3, 3])
            # V9 : SMConfig hypercharge values are the SM ones on SM structures
            vals = defaultdict(set)
            for s in tool["sm_states"]:
                c3s = sC * s["c3"] if abs(s["c3"]) != 1 else s["c3"]
                vals[(c3s, s["c2"])].add(str(sYc * s["Y"]))
            r["smconfig_values"] = {str(k): sorted(v) for k, v in vals.items()}
            r["checks"]["V9_SM_values_present"] = all(
                str(y) in vals.get((c3, c2), set())
                for (c3, c2, y) in SM_TARGETS.values())
        else:
            r["status"] = "OBSTRUCTED_no_SMConfig"
            out[M] = r
            continue

        core = ["V1_tY_in_span_t_m", "V2_field_level_agreement",
                "V3_kY_is_5_over_3", "V4_tY_dot_t_anom_zero", "V5_TrY_zero",
                "V6_TrY3_zero", "V7_mixed_zero", "V10_SMConfig_table_rebuilt"]
        r["status"] = "OK" if all(r["checks"][k] for k in core) else "BATTERY_FAIL"
        out[M] = r

    json.dump(out, open(OUTJSON, "w"), indent=1, sort_keys=True)
    ok = [m for m, v in out.items() if v["status"] == "OK"]
    print("parsed %d models; battery OK on %d" % (len(out), len(ok)))
    for m, v in sorted(out.items(), key=lambda kv: (len(kv[0]), kv[0])):
        if v["status"] != "OK":
            print("  %-9s %s %s" % (m, v["status"], v["notes"]))
        elif not v["checks"].get("V8_net_three_generations"):
            print("  %-9s OK but net = %s" % (m, v.get("sm_net")))
    print("written:", OUTJSON)


if __name__ == "__main__":
    main()
