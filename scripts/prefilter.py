"""
/ Phase A prefilter — Yukawa-aware re-scan of the 77-model MSSM-class
Z3xZ3 orbifolder catalog [ref], Phase A).

For each of the 77 models, by pure point-group + gauge arithmetic over the
on-disk spectra, determine:

  (a) does a candidate renormalizable chiral top triple (Q, u^c, H_u) exist:
      chiral (non-vector-like after CPT reduction) Q and u^c with the correct
      gauge quantum numbers, any H_u-type doublet, twist sums
      Sum(k,l) == (0,0) mod 3 AND exact U(1)^n gauge invariance (all U(1)s,
      including hidden and anomalous);
  (b) same for the down (Q, d^c, H_d) and lepton (L, e^c, H_d) Yukawas;
  (c) three-generation fixed-point triplication structure in the relevant
      sectors (a generation-direction fixed-point label taking 3 values);
  (d) candidate u^c and d^c in different twisted sectors (three-epsilon
      support), with the same chiral Q class coupling to both (strict) and
      without that requirement (loose).

Data sources (all on disk; no numbers from memory):
  - catalogue/inputs/parsed_spectrum.json        per-label sector, fixed point,
                                               chirality, rep, U(1) charges
                                               (parsed mirror of
                                               orbifolder/data/orbifolder_raw_output.txt)
  - catalogue/inputs/sm_identification.json      su3_pos / su2_pos (observable
                                               SU(3) x SU(2) factor indices)
  - u1_charges/superseded_fit/hypercharge_identification.json  per-model hypercharge
                                               embedding alpha (Y = alpha. q)
                                               + its validation flag n_valid

Conventions and rules enforced [ref]:
  - CPT double-listing (S5.18): every physical multiplet is printed twice,
    `_l` in T(k,l) and `_r` in T(-k,-l) with conjugate rep and negated
    charges. The tool VERIFIES this multiset identity exactly per model
    before using the `_l` entries as the physical left-chiral superfields.
  - Self-conjugate rep care (S5.9): SU(2) reps, adjoints, the SU(4) sextet
    and the SU(6) 20 are self-conjugate; conjugation of the signed dim is
    identity for these, -d otherwise.
  - Chirality ("non-vector-like after CPT reduction"): vector-like pairing is
    evaluated per SM class (conjugate observable rep, opposite hypercharge,
    hidden non-abelian singlets, any hidden U(1) charges) through the
    string-scale decoupling channel: a particle/anti-state pair can acquire a
    mass iff its BILINEAR is point-group allowed (sectors sum to (0,0) mod 3;
    hidden U(1) charges soaked by untwisted singlet VEVs — generic, not
    epsilon-suppressed). A left-chiral state is CHIRAL iff at least one
    MAXIMUM matching of that pairing graph leaves it unmatched (generous /
    necessary-condition semantics). This reproduces exactly:
    MSSM61's U-sector Q (F_13) and u^c (F_15) are eaten in every maximum
    matching (their U-sector anti-partners have no other PG-compatible
    partner), while the twisted fixed-point generations survive. Pairings
    requiring TWISTED singlet insertions are NOT counted as decoupling (those
    VEVs are the epsilon-suppressed flavons of the program's FN mechanism).
    Exact-class bare chirality and SM-level nets are recorded as supplementary.
  - No proxying between models (S5.11). Models without an on-disk hypercharge
    embedding are DATA-GAP for the alpha-dependent filters; an alpha-free
    necessary-condition check ("weak filters", scanned over ALL SU(3)xSU(2)
    factor pairs) is still evaluated and reported for them.

Scope limits: point group + U(1)^n invariance are NECESSARY conditions only;
space-group/fixed-point rules and R-charge/H-momentum conservation are NOT
checked here (that is Phase B, orbifolder CreateCouplings). A model that
passes Phase A may still fail Phase B; a model that fails Phase A cannot pass.

Validation case: MSSM61 must FAIL filter (a) (result: no chiral top
triple; the sole PG+U(1)-invariant up-type trilinear is the vector-like
U-sector F_13 F_15 F_14) and must reproduce the down/lepton
candidate classes (Q T(2,1) x d^c T(1,2) F_109-class x F_4; L T(1,2)
F_111-class x e^c T(2,1) F_158-class x F_4). The tool asserts all of this.

Outputs:
  - catalogue/inputs/prefilter_table_superseded.json    full machine-readable results
  - [ref]  human summary + 77-row table

Usage:  python scripts/prefilter.py   (from F:\\physics)
"""

import json
import re
import itertools
from collections import Counter, defaultdict
from datetime import date

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _pkg import load_json as _ldj, data_path as _dp, out_path as _op
SPECTRUM_FILE = _dp("parsed_spectrum.json.gz")
SM_FILE = _dp("sm_identification.json")
HYPERCHARGE_FILE = _dp("hypercharge_identification.json")
OUT_JSON = _op("prefilter_table_regenerated.json")
OUT_MD = _op("[ref]")

CHARGE_ROUND = 4      # decimals for exact-class charge keys (precedent: identify_hypercharge.py)
U1_SUM_TOL = 1e-6     # |sum of a U(1) charge over a trilinear| must be below this
Y_TOL = 0.02          # tolerance for matching a state's Y to an SM hypercharge


# ----------------------------------------------------------------------------
# gauge-group / rep helpers
# ----------------------------------------------------------------------------

def parse_factors(gauge_group_string):
    """Return the list of N for the non-abelian SU(N) factors, in rep-vector order."""
    factors = []
    for chunk in gauge_group_string.split(" and "):
        for tok in chunk.split(" x "):
            m = re.match(r"^SU\((\d+)\)$", tok.strip())
            if m:
                factors.append(int(m.group(1)))
    return factors


def is_self_conjugate(N, absdim):
    """Self-conjugacy of an SU(N) irrep given by |signed dim| (CLAUDE S5.9).

    Singlets, all SU(2) reps (pseudo-real), adjoints (N^2-1), the SU(4)
    sextet (rank-2 antisym, Spin(6) vector) and the SU(6) 20 (rank-3 antisym)
    are self-conjugate. Everything else conjugates by sign flip of the
    signed dim. Validated: CPT double-listing multiset identity holds
    exactly on all 77 models under this table.
    """
    return (absdim == 1 or N == 2 or absdim == N * N - 1
            or (N, absdim) == (4, 6) or (N, absdim) == (6, 20))


def norm_rep(rep, factor_Ns):
    """Normalize signed dims: self-conjugate reps get +|d| (canonical sign)."""
    return tuple(abs(d) if is_self_conjugate(N, abs(d)) else d
                 for N, d in zip(factor_Ns, rep))


def conj_rep(rep, factor_Ns):
    """Conjugate a (normalized) rep tuple."""
    return tuple(abs(d) if is_self_conjugate(N, abs(d)) else -d
                 for N, d in zip(factor_Ns, rep))


def charge_key(u1_charges, negate=False):
    s = -1.0 if negate else 1.0
    return tuple(round(s * c, CHARGE_ROUND) + 0.0 for c in u1_charges)


# ----------------------------------------------------------------------------
# per-model state extraction and CPT reduction
# ----------------------------------------------------------------------------

class State(object):
    """One physical left-chiral multiplet (one `_l` detail-block entry)."""
    __slots__ = ("label", "sector", "fp", "rep", "q", "cls")

    def __init__(self, label, entry, factor_Ns):
        self.label = label
        self.sector = tuple(entry["sector"])
        self.fp = tuple(entry["fixed_point"])
        self.rep = norm_rep(entry["representation"], factor_Ns)
        self.q = tuple(float(c) for c in entry["u1_charges"])
        self.cls = (self.rep, charge_key(self.q))


def cpt_check_and_reduce(field_label_map, factor_Ns):
    """Verify the CPT double-listing identity; return (states, n_mismatch).

    `_l` multiset keyed (sector, norm rep, charges) must equal the `_r`
    multiset after CPT conversion (sector -> (-k,-l) mod 3, rep -> conjugate,
    charges -> negated). Physical left-chiral states = the `_l` entries.
    """
    lmul, rmul = Counter(), Counter()
    states = []
    for label, entries in field_label_map.items():
        for e in entries:
            sec = tuple(e["sector"])
            if e["chirality"] == "l":
                lmul[(sec, norm_rep(e["representation"], factor_Ns),
                      charge_key(e["u1_charges"]))] += 1
                states.append(State(label, e, factor_Ns))
            else:
                csec = ((3 - sec[0]) % 3, (3 - sec[1]) % 3)
                rmul[(csec, conj_rep(e["representation"], factor_Ns),
                      charge_key(e["u1_charges"], negate=True))] += 1
    n_mismatch = sum((lmul - rmul).values()) + sum((rmul - lmul).values())
    return states, n_mismatch


# ----------------------------------------------------------------------------
# vector-like pairing / chirality by maximum matching
# ----------------------------------------------------------------------------

def pg_bilinear_ok(s1, s2):
    """Point-group rule for a bare (untwisted-singlet-dressed) mass term."""
    return ((s1.sector[0] + s2.sector[0]) % 3 == 0 and
            (s1.sector[1] + s2.sector[1]) % 3 == 0)


def _max_matching(adj_a, skip_p=None):
    """Kuhn's algorithm. adj_a: list (per anti-state) of particle indices.
    Returns maximum matching size, optionally with one particle removed."""
    match_p = {}

    def try_augment(a, seen):
        for p in adj_a[a]:
            if p == skip_p or p in seen:
                continue
            seen.add(p)
            if p not in match_p or try_augment(match_p[p], seen):
                match_p[p] = a
                return True
        return False

    size = 0
    for a in range(len(adj_a)):
        if try_augment(a, set()):
            size += 1
    return size


def survivable_set(particles, antis):
    """Indices of `particles` that are left unmatched by at least one MAXIMUM
    matching of the vector-like pairing graph (edge iff the bilinear is
    point-group allowed). These are the chiral candidates; everything else is
    eaten by string-scale vector-like decoupling in every maximum pairing."""
    if not antis:
        return set(range(len(particles)))
    adj_a = [[i for i, p in enumerate(particles) if pg_bilinear_ok(p, a)]
             for a in antis]
    nu = _max_matching(adj_a)
    out = set()
    for i in range(len(particles)):
        if _max_matching(adj_a, skip_p=i) == nu:
            out.add(i)
    return out


# ----------------------------------------------------------------------------
# role identification (alpha-dependent)
# ----------------------------------------------------------------------------

def hidden_singlet(state, su3_pos, su2_pos):
    return all(abs(d) == 1 for i, d in enumerate(state.rep)
               if i not in (su3_pos, su2_pos))


def identify_roles(states, su3_pos, su2_pos, alpha, sigma):
    """Return (roles, roles_relaxed): dicts role -> candidate state list,
    under orientation sigma.

    Roles (left-chiral superfields entering W), sigma = +1/-1 global
    color/hypercharge orientation:
      Q   (sigma*3, 2)_{ sigma/6}   chiral       u^c (-sigma*3, 1)_{-sigma*2/3} chiral
      d^c (-sigma*3, 1)_{ sigma/3}  chiral       L   (1, 2)_{-sigma/2}          chiral
      e^c (1, 1)_{ sigma}           chiral       H_u (1, 2)_{ sigma/2}          any
      H_d (1, 2)_{-sigma/2}         any
    All candidates must be singlets under every hidden non-abelian factor.
    "chiral" = survives at least one maximum vector-like pairing (see
    survivable_set); roles_relaxed lifts the chirality requirement (all
    tolerance-matched states) for diagnostics.
    """
    def sel(c3_want, c2_want, y_want):
        out = []
        for s in states:
            if not hidden_singlet(s, su3_pos, su2_pos):
                continue
            c3 = s.rep[su3_pos]
            c2 = abs(s.rep[su2_pos])
            if c2 != c2_want:
                continue
            if c3_want == 1 and abs(c3) != 1:
                continue
            if c3_want != 1 and c3 != c3_want:
                continue
            Y = sum(a * c for a, c in zip(alpha, s.q))
            if abs(Y - y_want) < Y_TOL:
                out.append(s)
        return out

    spec = {
        "Q": (sigma * 3, 2, sigma / 6.0),
        "uc": (-sigma * 3, 1, -sigma * 2.0 / 3.0),
        "dc": (-sigma * 3, 1, sigma / 3.0),
        "L": (1, 2, -sigma * 0.5),
        "ec": (1, 1, float(sigma)),
    }
    roles_relaxed = {r: sel(*sp) for r, sp in spec.items()}
    roles_relaxed["Hu"] = sel(1, 2, sigma * 0.5)
    roles_relaxed["Hd"] = list(roles_relaxed["L"])  # same quantum numbers, no chirality cut

    roles = {"Hu": roles_relaxed["Hu"], "Hd": roles_relaxed["Hd"]}
    for r in ("Q", "uc", "dc", "L", "ec"):
        c3w, c2w, yw = spec[r]
        antis = sel(-c3w if abs(c3w) == 3 else 1, c2w, -yw)
        surv = survivable_set(roles_relaxed[r], antis)
        roles[r] = [s for i, s in enumerate(roles_relaxed[r]) if i in surv]
    return roles, roles_relaxed


def sm_level_nets(states, su3_pos, su2_pos, alpha, sigma):
    """Supplementary: net chirality at SM-class level (c3, c2, Y) only."""
    counts = Counter()
    for s in states:
        if not hidden_singlet(s, su3_pos, su2_pos):
            continue
        c3 = s.rep[su3_pos]
        c2 = abs(s.rep[su2_pos])
        Y = sum(a * c for a, c in zip(alpha, s.q))
        counts[(c3, c2, round(Y, 3))] += 1

    def netof(c3, c2, y):
        return (counts.get((c3, c2, round(y, 3)), 0)
                - counts.get((-c3 if abs(c3) == 3 else c3, c2, round(-y, 3)), 0))

    return {
        "Q": netof(sigma * 3, 2, sigma / 6.0),
        "uc": netof(-sigma * 3, 1, -sigma * 2.0 / 3.0),
        "dc": netof(-sigma * 3, 1, sigma / 3.0),
        "Ldoub": netof(1, 2, -sigma * 0.5),
        "ec": netof(1, 1, float(sigma)),
    }


# ----------------------------------------------------------------------------
# trilinear checks (point group + exact U(1)^n)
# ----------------------------------------------------------------------------

def pg_ok(s1, s2, s3):
    return ((s1.sector[0] + s2.sector[0] + s3.sector[0]) % 3 == 0 and
            (s1.sector[1] + s2.sector[1] + s3.sector[1]) % 3 == 0)


def u1_ok(s1, s2, s3):
    return all(abs(a + b + c) < U1_SUM_TOL for a, b, c in zip(s1.q, s2.q, s3.q))


def find_triples(A, B, C, max_store=200):
    """All (a,b,c) in A x B x C passing PG + U(1)^n, deduplicated at
    (class, sector) level (one representative state per combo). Returns
    (list of state triples, truncated_flag). The three slots carry
    different reps in every use here, so slot distinctness is automatic."""
    def red(lst):
        g = {}
        for s in lst:
            g.setdefault((s.cls, s.sector), []).append(s)
        return g

    gA, gB, gC = red(A), red(B), red(C)
    out = []
    for (ka, sa) in gA.items():
        for (kb, sb) in gB.items():
            for (kc, sc) in gC.items():
                a, b, c = sa[0], sb[0], sc[0]
                if not pg_ok(a, b, c) or not u1_ok(a, b, c):
                    continue
                out.append((a, b, c))
                if len(out) >= max_store:
                    return out, True
    return out, False


# ----------------------------------------------------------------------------
# triplication (filter c)
# ----------------------------------------------------------------------------

def has_triplication_orbit(members):
    """members: list of States of one class in one twisted sector.
    True iff 3 of them have fixed-point 6-tuples equal in all but exactly
    one coordinate, which takes 3 distinct values (a Z3 generation
    direction). Returns (bool, varying_coordinate or None)."""
    fps = sorted(set(m.fp for m in members))
    if len(fps) < 3:
        return False, None
    ncoord = len(fps[0])
    for i in range(ncoord):
        groups = defaultdict(set)
        for fp in fps:
            masked = fp[:i] + fp[i + 1:]
            groups[masked].add(fp[i])
        for vals in groups.values():
            if len(vals) >= 3:
                return True, i
    return False, None


def role_triplication(candidates, restrict_classes=None):
    """Evaluate triplication over a role's candidate states.
    restrict_classes: optional set of (cls, sector) to restrict to (the
    classes appearing in passing triples). Returns dict."""
    by_cs = defaultdict(list)
    for s in candidates:
        if s.sector == (0, 0):
            continue  # untwisted states are not fixed-point localized
        if restrict_classes is not None and (s.cls, s.sector) not in restrict_classes:
            continue
        by_cs[(s.cls, s.sector)].append(s)
    for (cls, sec), members in sorted(by_cs.items(), key=lambda kv: -len(kv[1])):
        ok, coord = has_triplication_orbit(members)
        if ok:
            return {"has_orbit": True, "sector": list(sec),
                    "varying_coord": coord,
                    "example_labels": sorted(m.label for m in members)[:9]}
    return {"has_orbit": False, "sector": None, "varying_coord": None,
            "example_labels": []}


# ----------------------------------------------------------------------------
# alpha-free weak filters (necessary conditions, no hypercharge needed)
# ----------------------------------------------------------------------------

def weak_filters(states, factor_Ns):
    """Alpha-free NECESSARY conditions, scanned over ALL SU(3)xSU(2) factor
    pairs and both color orientations. No hypercharge and no chirality cut
    (every alpha-dependent candidate set is a subset of these), so a FAIL
    here is a robust FAIL of the corresponding full filter under ANY
    hypercharge embedding for that factor pair.

    weak_quark: exists (3,2)-type x (-3,1)-type x hidden-singlet doublet
      trilinear passing PG + U(1)^n. Necessary for (a) AND (b_down).
    weak_lepton: exists hidden-singlet doublet x hidden-singlet charged
      SU(2)-singlet x distinct hidden-singlet doublet passing PG + U(1)^n.
      Necessary for (b_lep).
    """
    pairs = [(i, j) for i, Ni in enumerate(factor_Ns)
             for j, Nj in enumerate(factor_Ns) if Ni == 3 and Nj == 2]
    result = {"pairs_tested": pairs, "weak_quark": False, "weak_lepton": False,
              "weak_quark_pairs": [], "weak_lepton_pairs": []}
    for (i3, i2) in pairs:
        singl = [s for s in states if hidden_singlet(s, i3, i2)]
        doublets = [s for s in singl if abs(s.rep[i3]) == 1 and abs(s.rep[i2]) == 2]
        su2sing = [s for s in singl if abs(s.rep[i3]) == 1 and abs(s.rep[i2]) == 1
                   and any(abs(c) > 1e-9 for c in s.q)]
        for sgn in (+1, -1):
            Qs = [s for s in singl if s.rep[i3] == sgn * 3 and abs(s.rep[i2]) == 2]
            Us = [s for s in singl if s.rep[i3] == -sgn * 3 and abs(s.rep[i2]) == 1]
            if Qs and Us and doublets:
                t, _ = find_triples(Qs, Us, doublets, max_store=1)
                if t:
                    result["weak_quark"] = True
                    if [i3, i2] not in result["weak_quark_pairs"]:
                        result["weak_quark_pairs"].append([i3, i2])
        found = False
        for a in doublets:
            for b in su2sing:
                for c in doublets:
                    if c.label == a.label:
                        continue
                    if pg_ok(a, b, c) and u1_ok(a, b, c):
                        found = True
                        break
                if found:
                    break
            if found:
                break
        if found:
            result["weak_lepton"] = True
            if [i3, i2] not in result["weak_lepton_pairs"]:
                result["weak_lepton_pairs"].append([i3, i2])
    return result


# ----------------------------------------------------------------------------
# per-model analysis
# ----------------------------------------------------------------------------

def triple_info(t):
    return {"labels": [s.label for s in t],
            "sectors": [list(s.sector) for s in t]}


def analyze_model(name, model_data, sm_rec, hy_rec):
    gg = model_data["gauge_group"]
    factor_Ns = parse_factors(gg)
    flm = model_data["field_label_map"]

    rec = {"model": name, "gauge_group": gg,
           "sm_status": sm_rec.get("status"),
           "su3_pos": sm_rec.get("su3_pos"), "su2_pos": sm_rec.get("su2_pos"),
           "n_u1": None, "tier": None, "data_gap": None, "sigma": None}

    # sanity: rep length vs factors
    any_entry = next(iter(flm.values()))[0]
    if len(any_entry["representation"]) != len(factor_Ns):
        rec["tier"] = "data_gap"
        rec["data_gap"] = "representation vector length != parsed non-abelian factor count"
        return rec
    rec["n_u1"] = len(any_entry["u1_charges"])

    # CPT reduction (S5.18)
    states, n_mismatch = cpt_check_and_reduce(flm, factor_Ns)
    rec["cpt_check"] = {"n_left_chiral": len(states), "n_mismatch": n_mismatch,
                        "pass": n_mismatch == 0}
    if n_mismatch != 0:
        rec["tier"] = "data_gap"
        rec["data_gap"] = ("CPT double-listing multiset mismatch (%d entries)"
                          % n_mismatch)
        return rec

    # alpha-free weak filters (all models, incl. DATA-GAP)
    rec["weak"] = weak_filters(states, factor_Ns)

    # hypercharge embedding
    alpha = hy_rec.get("alpha") if hy_rec else None
    n_valid = hy_rec.get("n_valid") if hy_rec else None
    if alpha is None:
        rec["tier"] = "data_gap"
        rec["data_gap"] = ("hypercharge alpha absent from "
                           "hypercharge_identification.json (entry: %s)"
                           % (hy_rec.get("error", "missing") if hy_rec else "missing"))
        return rec
    rec["alpha_n_valid"] = n_valid
    rec["tier"] = "full" if (n_valid or 0) >= 1 else "alpha_unvalidated"

    su3_pos, su2_pos = sm_rec["su3_pos"], sm_rec["su2_pos"]

    # orientation sigma: pick the one with more chiral Q candidates
    nq = {}
    for sg in (+1, -1):
        nq[sg] = len(identify_roles(states, su3_pos, su2_pos, alpha, sg)[0]["Q"])
    sigma = +1 if nq[+1] >= nq[-1] else -1
    rec["sigma"] = sigma
    roles, roles_relaxed = identify_roles(states, su3_pos, su2_pos, alpha, sigma)
    rec["candidate_counts"] = {r: len(v) for r, v in roles.items()}
    rec["candidate_counts_relaxed"] = {r: len(v) for r, v in roles_relaxed.items()}
    rec["sm_net"] = sm_level_nets(states, su3_pos, su2_pos, alpha, sigma)

    # ---- filter (a): chiral top triple
    a_triples, a_trunc = find_triples(roles["Q"], roles["uc"], roles["Hu"])
    rec["filter_a"] = {"pass": len(a_triples) > 0, "n_triples_classlevel": len(a_triples),
                       "truncated": a_trunc,
                       "examples": [triple_info(t) for t in a_triples[:5]]}

    # ---- filter (b): down and lepton
    d_triples, d_trunc = find_triples(roles["Q"], roles["dc"], roles["Hd"])
    l_triples = []
    for a in roles["L"]:
        for b in roles["ec"]:
            for c in roles["Hd"]:
                if c.label == a.label:
                    continue
                if pg_ok(a, b, c) and u1_ok(a, b, c):
                    l_triples.append((a, b, c))
    # dedupe lepton triples at (class,sector) level for reporting
    seen = set()
    l_dedup = []
    for t in l_triples:
        k = tuple((s.cls, s.sector) for s in t)
        if k not in seen:
            seen.add(k)
            l_dedup.append(t)
    rec["filter_b_down"] = {"pass": len(d_triples) > 0,
                            "n_triples_classlevel": len(d_triples),
                            "truncated": d_trunc,
                            "examples": [triple_info(t) for t in d_triples[:5]]}
    rec["filter_b_lep"] = {"pass": len(l_dedup) > 0,
                           "n_triples_classlevel": len(l_dedup),
                           "examples": [triple_info(t) for t in l_dedup[:5]]}
    rec["filter_b"] = {"pass": rec["filter_b_down"]["pass"] and rec["filter_b_lep"]["pass"]}

    # ---- filter (c): triplication in relevant sectors
    relevant = {
        "Q": set((t[0].cls, t[0].sector) for t in a_triples)
             | set((t[0].cls, t[0].sector) for t in d_triples),
        "uc": set((t[1].cls, t[1].sector) for t in a_triples),
        "dc": set((t[1].cls, t[1].sector) for t in d_triples),
        "L": set((t[0].cls, t[0].sector) for t in l_dedup),
        "ec": set((t[1].cls, t[1].sector) for t in l_dedup),
    }
    per_role = {}
    for role in ("Q", "uc", "dc", "L", "ec"):
        restrict = relevant[role] if relevant[role] else None
        per_role[role] = role_triplication(roles[role], restrict)
        per_role[role]["n_candidates"] = len(roles[role])
        per_role[role]["restricted_to_passing_triples"] = restrict is not None
        # diagnostic: orbit over ALL chiral classes of the role (no restriction)
        per_role[role]["has_orbit_unrestricted"] = \
            role_triplication(roles[role], None)["has_orbit"]
    c_pass = all(per_role[r]["n_candidates"] > 0 and per_role[r]["has_orbit"]
                 for r in ("Q", "uc", "dc", "L", "ec"))
    rec["filter_c"] = {"pass": c_pass, "per_role": per_role}

    # ---- filter (d): u^c and d^c in different sectors (three-epsilon support)
    d_strict, d_loose, example = False, False, None
    for tu in a_triples:
        for td in d_triples:
            if tu[1].sector != td[1].sector:
                d_loose = True
                if tu[0].cls == td[0].cls:
                    d_strict = True
                    example = {"up": triple_info(tu), "down": triple_info(td)}
                    break
        if d_strict:
            break
    rec["filter_d"] = {"pass": d_strict, "loose": d_loose, "example": example}

    # ---- diagnostics: relaxed filters with the chirality requirement lifted
    # (separates "no Yukawa-shaped invariant trilinear at all" from
    # "trilinear exists but only among vector-like states")
    ra, ra_tr = find_triples(roles_relaxed["Q"], roles_relaxed["uc"], roles["Hu"])
    rec["diagnostic_relaxed_a"] = {"n_triples_classlevel": len(ra), "truncated": ra_tr,
                                   "examples": [triple_info(t) for t in ra[:5]]}
    rd, rd_tr = find_triples(roles_relaxed["Q"], roles_relaxed["dc"], roles["Hd"])
    rec["diagnostic_relaxed_b_down"] = {"n_triples_classlevel": len(rd), "truncated": rd_tr,
                                        "examples": [triple_info(t) for t in rd[:5]]}
    rl = []
    seen_rl = set()
    for a in roles_relaxed["L"]:
        for b in roles_relaxed["ec"]:
            for c in roles["Hd"]:
                if c.label == a.label:
                    continue
                if pg_ok(a, b, c) and u1_ok(a, b, c):
                    k = tuple((s.cls, s.sector) for s in (a, b, c))
                    if k not in seen_rl:
                        seen_rl.add(k)
                        rl.append((a, b, c))
    rec["diagnostic_relaxed_b_lep"] = {"n_triples_classlevel": len(rl),
                                       "examples": [triple_info(t) for t in rl[:5]]}

    rec["pass_abcd"] = (rec["filter_a"]["pass"] and rec["filter_b"]["pass"]
                        and rec["filter_c"]["pass"] and rec["filter_d"]["pass"])
    return rec


# ----------------------------------------------------------------------------
# validation against (MSSM61)
# ----------------------------------------------------------------------------

def validate_mssm61(rec):
    """Assert the tool reproduces the MSSM61 results.
    Raises AssertionError with a clear message on any failure."""
    assert rec["tier"] in ("full", "alpha_unvalidated"), \
        "MSSM61 must be evaluable (alpha on disk)"
    assert rec["cpt_check"]["pass"] and rec["cpt_check"]["n_left_chiral"] == 258, \
        "MSSM61 must have 258 physical left-chiral multiplets (verification_A1a2 S3)"
    assert rec["filter_a"]["pass"] is False, \
        "VALIDATION FAILURE: MSSM61 passes filter (a) — tool is wrong " \
        "([ref]: no chiral top triple exists)"
    # relaxed diagnostic must find exactly the vector-like U-sector triple
    rel = rec["diagnostic_relaxed_a"]
    assert rel["n_triples_classlevel"] == 1, \
        "MSSM61 relaxed-a must find exactly 1 triple (the vector-like U-sector one)"
    labs = set(rel["examples"][0]["labels"])
    assert labs == {"F_13", "F_15", "F_14"}, \
        "MSSM61 relaxed-a triple must be {F_13,F_15,F_14}, got %s" % labs
    # down/lepton CreateCouplings-confirmed classes must appear among
    # the PG+U(1)-invariant trilinears when the chirality cut is lifted
    dlabels = set(l for ex in rec["diagnostic_relaxed_b_down"]["examples"]
                  for l in ex["labels"])
    assert dlabels & {"F_157", "F_172", "F_187"} and dlabels & {"F_109", "F_127", "F_145"} \
        and "F_4" in dlabels, \
        "MSSM61 relaxed b_down must include Q T(2,1) x d^c T(1,2) F_109-class x F_4 " \
        "(CreateCouplings-confirmed)"
    llabels = set(l for ex in rec["diagnostic_relaxed_b_lep"]["examples"]
                  for l in ex["labels"])
    assert llabels & {"F_111", "F_129", "F_147"} and llabels & {"F_158", "F_173", "F_188"}, \
        "MSSM61 relaxed b_lep must include L T(1,2) F_111-class x e^c T(2,1) F_158-class " \
        "(CreateCouplings-confirmed)"
    assert rec["filter_d"]["pass"] is False, \
        "MSSM61 must fail (d) — no chiral up-triple exists"
    return True


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def main():
    spectra = _ldj(SPECTRUM_FILE)
    sm = json.load(open(SM_FILE, encoding="utf-8", errors="replace"))
    hy = json.load(open(HYPERCHARGE_FILE, encoding="utf-8", errors="replace"))

    models = sorted(spectra.keys(), key=lambda x: int(x.replace("MSSM", "")))
    assert len(models) == 77, "expected 77 models, got %d" % len(models)

    rows = []
    for name in models:
        rec = analyze_model(name, spectra[name], sm.get(name, {}), hy.get(name, {}))
        rows.append(rec)
        print("%-9s tier=%-17s a=%s b_down=%s b_lep=%s c=%s d=%s weak_q=%s" % (
            name, rec["tier"],
            rec.get("filter_a", {}).get("pass", "-"),
            rec.get("filter_b_down", {}).get("pass", "-"),
            rec.get("filter_b_lep", {}).get("pass", "-"),
            rec.get("filter_c", {}).get("pass", "-"),
            rec.get("filter_d", {}).get("pass", "-"),
            rec.get("weak", {}).get("weak_quark", "-")))

    # validation case
    m61 = next(r for r in rows if r["model"] == "MSSM61")
    validate_mssm61(m61)
    print("\nVALIDATION: MSSM61 reproduces (no chiral top triple; "
          "down/lepton candidate classes recovered; relaxed-a = vector-like "
          "U-sector triple only).")

    # ---- summary bookkeeping
    evaluable = [r for r in rows if r["tier"] in ("full", "alpha_unvalidated")]
    full = [r for r in rows if r["tier"] == "full"]
    unval = [r for r in rows if r["tier"] == "alpha_unvalidated"]
    gaps = [r for r in rows if r["tier"] == "data_gap"]

    def npass(rs, key):
        return sum(1 for r in rs if r.get(key, {}).get("pass"))

    summary = {
        "date": str(date.today()),
        "phase": "catalogue flavour prefilter",
        "inputs": {"spectra": SPECTRUM_FILE, "sm_identification": SM_FILE,
                   "hypercharge": HYPERCHARGE_FILE},
        "definitions": {
            "chiral": "non-vector-like after CPT reduction (S5.18 double-listing "
                      "verified per model): survives at least one MAXIMUM "
                      "matching of the vector-like pairing graph, whose edges "
                      "connect SM-conjugate hidden-singlet states (conjugate "
                      "observable rep, opposite Y) with point-group-allowed "
                      "bilinear (sectors sum to (0,0) mod 3 — the string-scale "
                      "decoupling channel via untwisted singlet VEVs; "
                      "twisted-flavon-dressed pairings are epsilon-suppressed "
                      "and NOT counted as decoupling)",
            "filter_a": "exists chiral Q x chiral u^c x any H_u with "
                        "PG sum (0,0) mod 3 and all-U(1) sums < %g" % U1_SUM_TOL,
            "filter_b": "same for (Q,d^c,H_d) AND (L,e^c,H_d), L chiral, "
                        "H_d any Y=-1/2 doublet distinct from L",
            "filter_c": "each of Q,u^c,d^c,L,e^c has >=1 chiral candidate and "
                        ">=1 fixed-point triplication orbit (3 states, one "
                        "twisted sector, fixed points equal except one "
                        "coordinate taking 3 values) among classes in passing "
                        "triples (or all chiral classes if the filter failed)",
            "filter_d": "exists passing up-triple and down-triple with the "
                        "same chiral Q class and sector(u^c) != sector(d^c)",
            "scope": "PG + U(1)^n necessary conditions ONLY; space-group and "
                     "R-charge rules NOT checked (Phase B). 77-model catalog, "
                     "program-canonical hypercharge embeddings; NOT class-wide.",
        },
        "tiers": {"full": len(full), "alpha_unvalidated": len(unval),
                  "data_gap": len(gaps)},
        "pass_counts": {
            "a": {"full": npass(full, "filter_a"), "unvalidated": npass(unval, "filter_a"),
                  "evaluable": npass(evaluable, "filter_a")},
            "b_down": {"full": npass(full, "filter_b_down"),
                       "unvalidated": npass(unval, "filter_b_down"),
                       "evaluable": npass(evaluable, "filter_b_down")},
            "b_lep": {"full": npass(full, "filter_b_lep"),
                      "unvalidated": npass(unval, "filter_b_lep"),
                      "evaluable": npass(evaluable, "filter_b_lep")},
            "b": {"full": npass(full, "filter_b"), "unvalidated": npass(unval, "filter_b"),
                  "evaluable": npass(evaluable, "filter_b")},
            "c": {"full": npass(full, "filter_c"), "unvalidated": npass(unval, "filter_c"),
                  "evaluable": npass(evaluable, "filter_c")},
            "d": {"full": npass(full, "filter_d"), "unvalidated": npass(unval, "filter_d"),
                  "evaluable": npass(evaluable, "filter_d")},
        },
        "pass_abcd": [r["model"] for r in evaluable if r.get("pass_abcd")],
        "data_gap_list": [{"model": r["model"], "missing": r["data_gap"]} for r in gaps],
        "data_gap_weak_quark_pass": [r["model"] for r in gaps
                                     if r.get("weak", {}).get("weak_quark")],
        "gate1": None,
    }
    n_a = summary["pass_counts"]["a"]["evaluable"]
    gap_weak = summary["data_gap_weak_quark_pass"]
    if n_a == 0 and not gap_weak:
        summary["gate1"] = ("FIRES: 0 evaluable models pass filter (a) and every "
                            "DATA-GAP model fails the alpha-free weak-quark "
                            "necessary condition — no model in the catalog can "
                            "admit a renormalizable chiral top triple.")
    elif n_a == 0:
        summary["gate1"] = ("CONDITIONALLY FIRES: 0 evaluable models pass filter "
                            "(a); %d DATA-GAP models pass the alpha-free "
                            "weak-quark necessary condition and remain "
                            "undetermined: %s" % (len(gap_weak), gap_weak))
    else:
        summary["gate1"] = "DOES NOT FIRE: %d evaluable models pass filter (a)." % n_a

    json.dump({"summary": summary, "models": rows},
              open(OUT_JSON, "w", encoding="utf-8"), indent=1, default=str)
    print("\nwrote", OUT_JSON)
    write_md(summary, rows)
    print("wrote", OUT_MD)
    print("\nGate 1:", summary["gate1"])


def write_md(summary, rows):
    pc = summary["pass_counts"]
    L = []
    L.append("# Phase A prefilter — Yukawa-aware re-scan of the 77-model "
             "MSSM-class Z3xZ3 catalog\n")
    L.append("**Date:** %s. **Tool:** `scripts/prefilter.py`. "
             "**Machine-readable:** `catalogue/inputs/prefilter_table_superseded.json`.\n" % summary["date"])
    L.append("**Inputs:** `%s` (per-label sector/fixed-point/chirality/rep/U(1) "
             "charges, parsed mirror of `orbifolder/data/orbifolder_raw_output.txt`), "
             "`%s` (observable SU(3)xSU(2) factor positions), `%s` "
             "(program-canonical hypercharge embeddings Y = alpha.q).\n"
             % (summary["inputs"]["spectra"], summary["inputs"]["sm_identification"],
                summary["inputs"]["hypercharge"]))
    L.append("## 1. Definitions (what Phase A checks and what it does not)\n")
    for k, v in summary["definitions"].items():
        L.append("- **%s:** %s" % (k, v))
    L.append("\n- **CPT discipline (CLAUDE S5.18/S5.9):** the `_l` in T(k,l) <-> "
             "`_r` in T(-k,-l) double-listing was verified as an EXACT multiset "
             "identity (normalized reps: SU(2) reps, adjoints, SU(4) sextet, "
             "SU(6) 20 self-conjugate) for every model before any chirality "
             "conclusion; physical left-chiral superfields = the `_l` entries.")
    L.append("- **Tiers:** `full` = validated hypercharge embedding (n_valid >= 1 "
             "in hypercharge_identification.json); `alpha_unvalidated` = alpha on "
             "disk but its own doublet-consistency validation failed (n_valid = 0) "
             "— verdicts reported but conditional on that alpha; `data_gap` = no "
             "usable hypercharge embedding on disk (S5.11: no proxying).")
    L.append("- **Weak filters (alpha-free):** necessary conditions evaluated for "
             "ALL models over every SU(3)xSU(2) factor pair and both color "
             "orientations, requiring no hypercharge: weak_quark = chiral "
             "(3,2) x chiral (-3,1) x any hidden-singlet doublet passing PG+U(1)^n "
             "(necessary for (a) AND (b_down) under ANY embedding).\n")

    L.append("## 2. Headline counts\n")
    L.append("| Filter | full (n=%d) | alpha_unvalidated (n=%d) | evaluable total (n=%d) |"
             % (summary["tiers"]["full"], summary["tiers"]["alpha_unvalidated"],
                summary["tiers"]["full"] + summary["tiers"]["alpha_unvalidated"]))
    L.append("|---|---|---|---|")
    for key, label in (("a", "(a) chiral top triple"),
                       ("b_down", "(b) down Yukawa"),
                       ("b_lep", "(b) lepton Yukawa"),
                       ("b", "(b) both"),
                       ("c", "(c) triplication"),
                       ("d", "(d) u^c/d^c sector split")):
        L.append("| %s | %d | %d | %d |" % (label, pc[key]["full"],
                                            pc[key]["unvalidated"], pc[key]["evaluable"]))
    L.append("")
    L.append("Note: filter (d) presupposes (a) and (b_down) both passing (it "
             "compares sectors across passing up- and down-triples with a "
             "shared chiral Q class), so its count is bounded by that "
             "intersection.\n")
    L.append("**pass-(a) AND (b) AND (c) AND (d):** %s\n"
             % (", ".join(summary["pass_abcd"]) if summary["pass_abcd"] else "NONE"))
    L.append("**DATA-GAP models (%d):**\n" % len(summary["data_gap_list"]))
    for g in summary["data_gap_list"]:
        L.append("- %s — missing: %s" % (g["model"], g["missing"]))
    L.append("\nDATA-GAP models passing the alpha-free weak-quark necessary "
             "condition (undetermined for (a)): %s\n"
             % (", ".join(summary["data_gap_weak_quark_pass"]) or "none"))
    L.append("## 3. [ref]\n")
    L.append("**%s**\n" % summary["gate1"])

    # near-miss analysis over (a)-passing models
    apass = [r for r in rows if r["tier"] != "data_gap" and r["filter_a"]["pass"]]
    if apass:
        L.append("### 3.1 Structure of the (a)-passing set (near-miss analysis)\n")
        L.append("| Model | Tier | fails | c-orbit per role (Q/u/d/L/e) | "
                 "example chiral top triple (labels @ sectors) |")
        L.append("|---|---|---|---|---|")
        for r in apass:
            fails = [f.replace("filter_", "") for f in
                     ("filter_b_down", "filter_b_lep", "filter_c", "filter_d")
                     if not r[f]["pass"]]
            cro = "/".join("Y" if r["filter_c"]["per_role"][k]["has_orbit"] else "n"
                           for k in ("Q", "uc", "dc", "L", "ec"))
            ex = r["filter_a"]["examples"][0]
            exs = ", ".join("%s@T%s" % (l, tuple(s)) for l, s in
                            zip(ex["labels"], ex["sectors"]))
            L.append("| %s | %s | %s | %s | %s |"
                     % (r["model"], r["tier"], ", ".join(fails) or "none", cro, exs))
        L.append("")

    # MSSM61 validation row
    m61 = next(r for r in rows if r["model"] == "MSSM61")
    L.append("## 4. Validation case: MSSM61 (must FAIL filter (a))\n")
    L.append("- filter (a): **%s** ([ref]: no chiral top triple — reproduced)"
             % ("PASS" if m61["filter_a"]["pass"] else "FAIL"))
    L.append("- relaxed diagnostic (chirality requirement lifted): exactly %d "
             "PG+U(1)-invariant up-type triple(s): %s — the vector-like U-sector "
             "triple F_13 F_15 F_14 of `the coupling-run outputs in operators/orbifolder_couplings/"
             "[ref]` S3.3, and nothing else"
             % (m61["diagnostic_relaxed_a"]["n_triples_classlevel"],
                m61["diagnostic_relaxed_a"]["examples"][0]["labels"]))
    L.append("- relaxed b_down diagnostic: %d class-level triple(s), including the "
             "CreateCouplings-confirmed Q T(2,1) x d^c T(1,2) "
             "(F_109-class) x F_4 (asserted in-code); strict filter (b_down): %s"
             % (m61["diagnostic_relaxed_b_down"]["n_triples_classlevel"],
                "PASS" if m61["filter_b_down"]["pass"] else "FAIL"))
    L.append("- relaxed b_lep diagnostic: %d class-level triple(s), including the "
             "CreateCouplings-confirmed L T(1,2) (F_111-class) x e^c "
             "T(2,1) (F_158-class) x F_4 (asserted in-code); strict filter (b_lep): %s"
             % (m61["diagnostic_relaxed_b_lep"]["n_triples_classlevel"],
                "PASS" if m61["filter_b_lep"]["pass"] else "FAIL"))
    L.append("- filter (c): %s; filter (d): %s (no chiral up-triple exists)"
             % ("PASS" if m61["filter_c"]["pass"] else "FAIL",
                "PASS" if m61["filter_d"]["pass"] else "FAIL"))
    L.append("- All validation assertions passed in-code (`validate_mssm61`).\n")

    L.append("## 5. Full 77-row table\n")
    L.append("| Model | Tier | sig | (a) | (b_dn) | (b_lp) | (c) | (d) | weak_q | "
             "nQ/nu/nd/nL/ne (chiral cands) | note |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r["tier"] == "data_gap":
            L.append("| %s | data_gap | - | - | - | - | - | - | %s | - | %s |"
                     % (r["model"],
                        "P" if r.get("weak", {}).get("weak_quark") else "F"
                        if r.get("weak") else "-",
                        r["data_gap"]))
            continue
        cc = r["candidate_counts"]
        note = ""
        if r.get("pass_abcd"):
            note = "**SHORTLIST**"
        elif r["tier"] == "alpha_unvalidated":
            note = "alpha unvalidated (n_valid=0)"
        P = lambda f: "P" if r[f]["pass"] else "F"
        L.append("| %s | %s | %+d | %s | %s | %s | %s | %s | %s | %d/%d/%d/%d/%d | %s |"
                 % (r["model"], r["tier"], r["sigma"], P("filter_a"),
                    P("filter_b_down"), P("filter_b_lep"), P("filter_c"),
                    P("filter_d"),
                    "P" if r["weak"]["weak_quark"] else "F",
                    cc["Q"], cc["uc"], cc["dc"], cc["L"], cc["ec"], note))
    L.append("")
    L.append("## 6. Scope limits (honest)\n")
    L.append("- Phase A verdicts are NECESSARY-condition verdicts (point group + "
             "exact U(1)^n + non-abelian invariance by rep pairing). Space-group/"
             "fixed-point rules and R-charge/H-momentum conservation are NOT "
             "checked; Phase B (orbifolder CreateCouplings) must confirm every "
             "survivor. A Phase A PASS can become a Phase B FAIL; a Phase A FAIL "
             "is final at renormalizable order for that identification.")
    L.append("- Verdicts are per-model under the program-canonical hypercharge "
             "embedding and observable-factor choice on disk; `alpha_unvalidated` "
             "rows are conditional on an embedding that failed its own doublet "
             "validation. No claim extends beyond the 77-model catalog "
             "(CLAUDE S5.11; [ref] S4).")
    L.append("- 'Chiral' counts a state as vector-like only when it is eaten in "
             "EVERY maximum point-group-allowed pairing (generous, "
             "necessary-condition semantics). Pairings that would need "
             "twisted-flavon insertions (epsilon-suppressed in this program) "
             "are not counted as decoupling; if such states do decouple in a "
             "specific vacuum, Phase A survivors shrink further — another "
             "reason Phase A passes are necessary, not sufficient. SM-level "
             "net chirality per role is recorded in the JSON (`sm_net`).")
    open(OUT_MD, "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
