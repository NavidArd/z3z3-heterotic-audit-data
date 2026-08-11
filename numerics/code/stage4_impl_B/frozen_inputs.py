"""
Stage 4 -- Implementation B.  Frozen-input loader.

CONTRACT v2 REFRESH 2026-08-03 (post-[ref]).  Re-pointed EXPLICITLY, not silently, at
`data/sp3_vf_terms.json` sha256(16) = 7ca5382fabde107d (`[ref]` A-7.0) and at the
ADOPTED weight rule `W4` (`[ref]`, [ref]).  Superseded wording is
quoted in place [ref].

Reads ONLY frozen Stage 0--3 deliverables:

  * [ref]   (per-field n_I^(a); FROZEN [ref] + [ref]
                                                         addendum A-4.  The ADOPTED column is bound
                                                         BY ITS HEADER TAG -- never by position.)
  * spectrum/sp1_map.json                       (field roles / reps; FROZEN Gate SP)
  * operators/sp3_vf_terms.json                  (the 360 trilinears + assembly contract v2)
  * u1_charges/sp2_vd.json                        (levels, delta_GS^X, U(1) generators)
  * spectrum/mssm61_raw_block.txt               (per-field U(1) charges -- the source
                                                         [ref] names)

No implementation code of any other agent is read.  Convention M throughout.

--------------------------------------------------------------------------------------------
WHAT CHANGED IN THIS REFRESH, and why (all of it is contract v2, none of it is a free choice)
--------------------------------------------------------------------------------------------
1. `C-10` -- THE ADOPTED-RULE TAG ([ref] MF-5, BLOCKING FOR THE RE-RUN).  The superseded loader
   was `load_modular_weights_beta()`: it hard-coded the branch-(beta) `W1` column BY POSITION
   (`cells[7]`, `cells[8]`) and named its output `n_beta`.  Run unchanged against the regenerated
   `W4` table it would have rebound `W4 -> n_beta` SILENTLY -- the adopted numbers arriving under
   the superseded name.  It is replaced by `load_modular_weights(adopted_rule=...)`, which
       (i)   takes the adopted rule as an EXPLICIT switch (constructor argument / CLI `--rule`),
       (ii)  locates the column BY ITS HEADER TAG in the markdown header row,
       (iii) ASSERTS that tag against `assembly_contract.adopted_weight_rule.tag`,
       (iv)  REFUSES TO RUN on any mismatch (missing / renamed / moved column, or a caller asking
             for a rule the contract does not adopt), and
       (v)   emits the marker WEIGHT_RULE_W4_ADOPTED.
   It additionally re-derives the 180-row mover set against the SUPERSEDED `W1 (beta)` column
   carried in the same table, and cross-validates every adopted vector against the INDEPENDENT
   per-leg copy `terms[*].modular_weights_adopted` in sp3_vf_terms.json.

   NOTE ON BRANCH (U17).  `W4` is applied on the SAME branch-selected sector as `W1`, so `U17` is
   neither reopened nor resolved: branch (beta) stays adopted.  `branch` and `rule` are therefore
   TWO SWITCHES, and this loader keeps them separate so the distinction cannot be lost by naming.

2. The sp3 payload is bound to its published digest, so a re-point is loud.

3. Plane factors are read from the MACHINE-READABLE enum `fixture_factor_kind` (contract v2, A-7.1)
   instead of being re-derived from `dressing_class`/`subclass`.  Under `W4` all 540 class-B slots
   are the constant 1 -- the superseded reading `B1_weight1 -> Theta_0(T_a)` is quoted in place in
   `_plane_kind` and struck.  The 12 `null` kinds are MOOT eps_abc slots and are accepted ONLY on
   rows that carry `N_t := 0`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "..", "data"))

# --- reproduction package: shared model data lives in the topical folders ------
_PKG = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
_SEARCH = ("spectrum", "u1_charges", "operators", "numerics/data",
           "numerics/data/stage5")


def _D(name):
    """Resolve a deposited model-data file by basename inside the package."""
    for _sub in _SEARCH:
        _p = os.path.join(_PKG, _sub.replace("/", os.sep), name)
        if os.path.exists(_p):
            return _p
    return os.path.join(DATA, name)
# ------------------------------------------------------------------------------


N_FIELDS = 258
N_COORD = 262
IDX_S = 0
IDX_T = (1, 2, 3)
IDX_PHI0 = 4

# --- the explicit switches (C-10).  Defaults are the contract v2 adopted values; both are
# --- asserted against the contract, so a stale default cannot silently survive a re-issue.
ADOPTED_RULE_DEFAULT = "W4"
ADOPTED_BRANCH_DEFAULT = "beta"
EXPECTED_SP3_SHA16 = "7ca5382fabde107d"
  # digest of the deposited copy; the prose provenance fields were
  # neutralised for public release, no numeric content was changed        # [ref] A-7.0

_WROW = re.compile(r"^\|\s*(F_\d+)\s*\|")
_HDRROW = re.compile(r"^\|\s*field\s*\|")


class ContractMismatch(RuntimeError):
    """Raised instead of running.  C-10 clause (iv)."""


# --------------------------------------------------------------------------------------
# 0.  the frozen assembly contract, bound to its digest
# --------------------------------------------------------------------------------------

def load_sp3(expect_sha16: str = EXPECTED_SP3_SHA16):
    path = _D("sp3_vf_terms.json")
    raw = open(path, "rb").read()
    got = hashlib.sha256(raw).hexdigest()[:16]
    if expect_sha16 is not None and got != expect_sha16:
        raise ContractMismatch(
            f"sp3_vf_terms.json digest {got} != expected {expect_sha16}. "
            "Neither implementation may be silently re-pointed [ref] A-7.8 step 1)."
        )
    return json.loads(raw.decode("utf-8")), got


# --------------------------------------------------------------------------------------
# 1.  modular weights n_I^(a)  --  ADOPTED RULE, BOUND BY HEADER TAG  (C-10)
# --------------------------------------------------------------------------------------

def _header_cells(line: str):
    return [c.strip().strip("*").strip() for c in line.strip().strip("|").split("|")]


def _vec3(cell: str, where: str):
    v = [float(Fraction(x.strip())) for x in cell.strip().lstrip("(").rstrip(")").split(",")]
    if len(v) != 3:
        raise ContractMismatch(f"weight vector at {where} is not 3 long: {cell!r}")
    return v


def load_modular_weights(sp3: dict,
                         adopted_rule: str = ADOPTED_RULE_DEFAULT,
                         branch: str = ADOPTED_BRANCH_DEFAULT):
    """Return (names, n_adopted[258,3], n_superseded[258,3], sectors, reps, sums, record).

    C-10.  `adopted_rule` is an EXPLICIT switch.  The column is found BY HEADER TAG; the tag is
    asserted against the contract; anything else refuses to run.
    """
    awr = sp3["assembly_contract"]["adopted_weight_rule"]
    contract_tag = awr["tag"]
    contract_header = awr["column_header_in_the_weight_table"]
    contract_marker = awr["marker"]

    if adopted_rule != contract_tag:
        raise ContractMismatch(
            f"caller asked for weight rule {adopted_rule!r} but the frozen contract adopts "
            f"{contract_tag!r} (assembly_contract.adopted_weight_rule.tag). REFUSING TO RUN."
        )
    if branch != ADOPTED_BRANCH_DEFAULT:
        raise ContractMismatch(
            f"branch {branch!r} requested; [ref] M5 adopts (beta) and W4 leaves U17 untouched "
            "(adopted_weight_rule.branch_is_UNTOUCHED). REFUSING TO RUN."
        )

    path = _D("mssm61_matter_modular_weights.md")
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()

    hdrs = [l for l in lines if _HDRROW.match(l.strip())]
    if len(hdrs) != 1:
        raise ContractMismatch(f"expected exactly one weight-table header row, found {len(hdrs)}")
    cells = _header_cells(hdrs[0])

    # ---- (ii) locate BY HEADER TAG, never by position
    hits = [i for i, c in enumerate(cells) if c == contract_header]
    if len(hits) != 1:
        raise ContractMismatch(
            f"adopted column header {contract_header!r} found {len(hits)} times in "
            f"{cells!r}. The column is absent, renamed or duplicated. REFUSING TO RUN."
        )
    col = hits[0]
    # ---- (iii) assert the tag the located header itself carries
    header_tag = cells[col].split()[0]
    if header_tag != contract_tag:
        raise ContractMismatch(f"located header {cells[col]!r} carries tag {header_tag!r} "
                               f"!= contract tag {contract_tag!r}. REFUSING TO RUN.")
    if cells[col + 1] != "Sum":
        raise ContractMismatch(f"column right of the adopted column is {cells[col+1]!r}, not 'Sum'")

    # the SUPERSEDED W1(beta) column, for the mover audit; also bound by header tag
    sup_hits = [i for i, c in enumerate(cells) if c.startswith("W1 (beta)")]
    if len(sup_hits) != 1:
        raise ContractMismatch("the superseded 'W1 (beta)...' column must be present exactly once "
                               "(A-7.3: the contract re-derives the 180-row mover set against it)")
    sup = sup_hits[0]

    names, nad, nsup, sectors, reps, sums = [], [], [], [], [], []
    for line in lines:
        s = line.strip()
        if not _WROW.match(s):
            continue
        c = [x.strip() for x in s.strip("|").split("|")]
        if len(c) != len(cells):
            raise ContractMismatch(f"row {c[0]!r} has {len(c)} cells, header has {len(cells)}")
        names.append(c[0])
        sectors.append(c[1])
        reps.append(c[5])
        nad.append(_vec3(c[col], c[0]))
        nsup.append(_vec3(c[sup], c[0]))
        sums.append(float(Fraction(c[col + 1].strip())))

    if len(names) != N_FIELDS:
        raise ContractMismatch(f"expected 258 weight rows, got {len(names)}")
    if names != [f"F_{i}" for i in range(1, N_FIELDS + 1)]:
        raise ContractMismatch("weight rows are not in F_1..F_258 order")

    n_ad = np.array(nad, dtype=float)
    n_sup = np.array(nsup, dtype=float)
    if not np.allclose(n_ad.sum(axis=1), np.array(sums)):
        raise ContractMismatch("printed Sum column disagrees with the adopted per-plane vectors")

    # ---- the mover audit the contract requires of the generator (I-22), repeated independently
    mov_plane = int(np.any(n_ad != n_sup, axis=1).sum())
    mov_sum = int((n_ad.sum(axis=1) != n_sup.sum(axis=1)).sum())
    want = int(awr["what_it_moved"]["rows_moved"])
    if not (mov_plane == mov_sum == want):
        raise ContractMismatch(
            f"mover set is ({mov_plane} per-plane, {mov_sum} Sum) but the contract says {want}. "
            "The adopted column is not the one the contract describes. REFUSING TO RUN.")

    record = dict(
        cross_check="C-10",
        rule_requested=adopted_rule, contract_tag=contract_tag, header_tag=header_tag,
        column_header=contract_header, column_index_found=col,
        bound_by="HEADER TAG (never by position)",
        superseded_column=cells[sup], superseded_column_index=sup,
        branch_switch=branch,
        branch_note=awr["branch_is_UNTOUCHED"],
        movers_vs_superseded=dict(per_plane=mov_plane, sum_a_n=mov_sum, contract=want,
                                  identical_sets=bool(np.array_equal(
                                      np.any(n_ad != n_sup, axis=1),
                                      n_ad.sum(axis=1) != n_sup.sum(axis=1)))),
        mover_sectors=_count(np.array(sectors)[np.any(n_ad != n_sup, axis=1)]),
        MARKER=contract_marker,
    )
    return names, n_ad, n_sup, sectors, reps, np.array(sums), record


def _count(a):
    out = {}
    for x in a:
        out[str(x)] = out.get(str(x), 0) + 1
    return dict(sorted(out.items()))


# --------------------------------------------------------------------------------------
# 2.  per-field U(1) charges from the raw orbifolder block
# --------------------------------------------------------------------------------------

# e.g.  "    3 (  1,  1,  1,  2)_l  U(1) : (    1,    1,-23/3,    4, 14/3,   -7, -1/3,    3)  F_16 "
_CHARGE_LINE = re.compile(
    r"^\s*(\d+)\s*\(([^)]*)\)_l\s+U\(1\)\s*:\s*\(([^)]*)\)\s+(F_\d+)\s*$"
)


def load_u1_charges():
    """Return (q[258,8] float, rep_tuples[258] tuple[int,int,int,int]).

    Only the labelled per-sector listing lines (which carry the F_n tag) are read; the
    unlabelled summary block at the top of the file is skipped by requiring the tag.
    """
    path = _D("mssm61_raw_block.txt")
    q = {}
    reps = {}
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = _CHARGE_LINE.match(line.rstrip("\n"))
            if not m:
                continue
            _mult, rep_s, q_s, name = m.groups()
            vals = [float(Fraction(x.strip())) for x in q_s.split(",")]
            assert len(vals) == 8, line
            rep = tuple(int(x.strip()) for x in rep_s.split(","))
            assert len(rep) == 4, line
            if name in q:
                # the same field is printed once per sector block; require consistency
                assert np.allclose(q[name], vals), f"charge mismatch for {name}"
                assert reps[name] == rep, f"rep mismatch for {name}"
            q[name] = vals
            reps[name] = rep
    missing = [f"F_{i}" for i in range(1, N_FIELDS + 1) if f"F_{i}" not in q]
    assert not missing, f"charges missing for {missing[:10]} ({len(missing)} fields)"
    Q = np.array([q[f"F_{i}"] for i in range(1, N_FIELDS + 1)], dtype=float)
    R = [reps[f"F_{i}"] for i in range(1, N_FIELDS + 1)]
    return Q, R


# --------------------------------------------------------------------------------------
# 3.  the 360 trilinears
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Trilinear:
    term_id: str
    legs: tuple           # 0-based field indices into 0..257
    plane_kind: tuple     # per plane a in {0,1,2}: one of 'TH0','THC','ONE'
    status: str
    theta_product: str
    leading_eps_power: int


# contract v2 machine-readable enum -> this implementation's internal factor code
_KIND_MAP = {"THETA_0": "TH0", "THETA_C": "THC", "CONST_1": "ONE"}


def _plane_kind(pl, row):
    """Read the plane factor from the CONTRACT v2 machine-readable enum `fixture_factor_kind`.

    SUPERSEDED READING, quoted in place [ref] and STRUCK: under contract v1 this
    routine re-derived the factor from (dressing_class, subclass) with
        `B_two_localised` + `B1_weight1`  ->  const * Theta_0(T_a)   [fixture THETA_B1_a]
    Under `W4` every one of the 540 class-B slots requires weight 0, hence is a CONSTANT, and the
    fixture carries THETA_B1_a = 1 (test_fixture_F_A, contract v2).  That is the ONE fixture value
    that moves in the re-issue and it is the whole of the change to W.

    Deriving the factor from a sentence was the contract's own recorded failure mode (three
    instances of under-labelled checks); the enum removes the parse.
    """
    k = pl.get("fixture_factor_kind", "__ABSENT__")
    if k == "__ABSENT__":
        raise ContractMismatch("plane record has no `fixture_factor_kind` -- this is a contract-v1 "
                               "payload; contract v2 (A-7.1) is required.")
    if k is None:
        # accepted ONLY on the moot eps_abc rows, which carry N_t := 0 and never enter W_Y
        if not row["amplitude_status"].startswith("VANISHES"):
            raise ContractMismatch(f"null fixture_factor_kind on a SURVIVING row {row['term_id']}")
        return "ONE"          # never consumed: the row is omitted from W_Y
    if k not in _KIND_MAP:
        raise ContractMismatch(f"unknown fixture_factor_kind {k!r}")
    return _KIND_MAP[k]


def load_terms(name_to_idx, blob):
    out = []
    for row in blob["terms"]:
        legs = tuple(name_to_idx[n] for n in row["legs"])
        kinds = tuple(_plane_kind(p, row) for p in row["planes"])
        # the per-plane enum is also published on Y_dressing; require the two copies to agree
        yk = row["Y_dressing"]["fixture_factor_kind_per_plane"]
        if [p.get("fixture_factor_kind") for p in row["planes"]] != list(yk):
            raise ContractMismatch(f"{row['term_id']}: planes[].fixture_factor_kind disagrees with "
                                   "Y_dressing.fixture_factor_kind_per_plane")
        out.append(
            Trilinear(
                term_id=row["term_id"],
                legs=legs,
                plane_kind=kinds,
                status=row["amplitude_status"],
                theta_product=row["Y_dressing"]["theta_product"],
                leading_eps_power=int(row["Y_dressing"]["leading_eps_power"]),
            )
        )
    assert len(out) == 360
    return out


# --------------------------------------------------------------------------------------
# 4.  assembled spectrum record
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Spectrum:
    names: list
    n_adopted: np.ndarray     # (258,3)  ADOPTED rule W4, branch (beta)
    n_superseded: np.ndarray  # (258,3)  W1 (beta), carried for the C-10 mover audit only
    sectors: list
    reps: list                # (258,) tuples (SU4h, SU3h, SU3c, SU2L) signed
    q_u1: np.ndarray          # (258,8)
    terms: list               # Trilinear
    sp3: dict                 # the whole frozen sp3 json
    sp2: dict                 # the whole frozen sp2 json
    levels_u1: np.ndarray     # (8,)
    delta_GS_X: float
    weight_rule: dict         # the C-10 record
    sp3_sha16: str


def load_spectrum(adopted_rule: str = ADOPTED_RULE_DEFAULT,
                  branch: str = ADOPTED_BRANCH_DEFAULT,
                  expect_sha16: str = EXPECTED_SP3_SHA16) -> Spectrum:
    sp3, sha16 = load_sp3(expect_sha16)
    names, n_ad, n_sup, sectors, reps_md, _sums, rec = load_modular_weights(
        sp3, adopted_rule=adopted_rule, branch=branch)
    q_u1, reps_raw = load_u1_charges()

    # cross-check the two independent rep sources agree (weights md vs raw block)
    for i, (rm, rr) in enumerate(zip(reps_md, reps_raw)):
        rm_t = tuple(int(x) for x in rm.strip("()").split(","))
        assert rm_t == rr, f"rep mismatch at F_{i+1}: {rm_t} vs {rr}"

    # and against sp1_map.json::field_roles
    with open(_D("sp1_map.json"), "r", encoding="utf-8", errors="replace") as fh:
        sp1 = json.load(fh)
    for i in range(N_FIELDS):
        want = sp1["field_roles"][f"F_{i+1}"]["rep"]
        got = "(" + ",".join(str(x) for x in reps_raw[i]) + ")"
        assert want.replace(" ", "") == got, f"sp1 rep mismatch at F_{i+1}: {want} vs {got}"

    name_to_idx = {n: i for i, n in enumerate(names)}
    terms = load_terms(name_to_idx, sp3)

    # ---- C-10 (continued): the adopted weights are ALSO published per leg inside sp3_vf_terms.json.
    #      Two independent transcriptions of the same object -> require them equal.  This is the
    #      check that would have caught a position-bound loader even if the header had not moved.
    n_mismatch = []
    for row in sp3["terms"]:
        for leg, w in zip(row["legs"], row["modular_weights_adopted"]):
            v = np.array([float(Fraction(x)) for x in w])
            if not np.array_equal(v, n_ad[name_to_idx[leg]]):
                n_mismatch.append((row["term_id"], leg))
    if n_mismatch:
        raise ContractMismatch(
            f"{len(n_mismatch)} legs disagree between the weight table's adopted column and "
            f"sp3_vf_terms.json::terms[].modular_weights_adopted, e.g. {n_mismatch[:3]}")
    rec["cross_validated_against_sp3_per_leg_copy"] = dict(
        legs_checked=sum(len(r["legs"]) for r in sp3["terms"]), mismatches=0)

    with open(_D("sp2_vd.json"), "r", encoding="utf-8", errors="replace") as fh:
        sp2 = json.load(fh)
    levels = np.array(sp2["B_u1_levels"]["level_matrix_diag"], dtype=float)
    dgsx = float(sp2["E_VD_assembled"]["delta_GS_X_value"])

    return Spectrum(
        names=names, n_adopted=n_ad, n_superseded=n_sup, sectors=sectors, reps=reps_raw,
        q_u1=q_u1, terms=terms, sp3=sp3, sp2=sp2, levels_u1=levels, delta_GS_X=dgsx,
        weight_rule=rec, sp3_sha16=sha16,
    )


if __name__ == "__main__":  # smoke test / CLI switch demonstration
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", default=ADOPTED_RULE_DEFAULT, help="adopted weight rule tag (C-10)")
    ap.add_argument("--branch", default=ADOPTED_BRANCH_DEFAULT)
    a = ap.parse_args()
    sp = load_spectrum(adopted_rule=a.rule, branch=a.branch)
    print("sp3 sha256(16)", sp.sp3_sha16)
    print(json.dumps(sp.weight_rule, indent=1))
    print("fields", len(sp.names), "terms", len(sp.terms))
    print("Sum_a n set:", sorted(set(np.round(sp.n_adopted.sum(axis=1), 9).tolist())))
