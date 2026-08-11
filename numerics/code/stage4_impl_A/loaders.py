"""Stage-4 Implementation A -- frozen-document loaders.

REFRESHED 2026-08-03 to ``[ref]`` addendum **A-7 (contract v2 -- W4)**.  The refresh
closes cross-check **C-10** (adopted-rule tag, header-tag column binding) and **C-9a** (the 12-row
threshold ordering, asserted at load time).  Superseded behaviour is quoted in place
(``[ref]`` Sec.8.6); no number in this module is hand-entered.

Reads ONLY frozen Stage-0..3 deliverables:

  * ``[ref]``  -- per-field modular weights.  The
    ADOPTED column is **W4** ([ref], ``U1`` CLOSED); ``W1 (beta)`` is SUPERSEDED and kept
    printed, ``W1 (alpha)`` and ``W2`` are audit-only.  Columns are bound **by header tag, never
    by position** -- see ``C10`` below and the hazard measured in SP-3 A-7.3.
  * ``spectrum/sp1_map.json``                      -- field roles, sectors, reps, 262-patch.
  * ``u1_charges/sp2_vd.json``                       -- SP-2 invariants (levels, delta_GS^X).
  * ``operators/sp3_vf_terms.json``                 -- the 360 trilinears + assembly contract.
  * ``spectrum/mssm61_raw_block.txt``              -- Stage-0 ground-truth spectrum; the only
    on-disk source of the per-field U(1)^8 charges that ``V_D`` (SP-2 Sec.3.2) needs.  See the
    ambiguity register (AMB-1) in the report.

Nothing here reads any implementation (Stage-4 twin B, legacy potential code,...).

Convention M throughout.  No number below is invented: every quantity is parsed, and the parse is
checked against frozen invariants in ``selftest()``.

FROZEN 2026-08-03 -- [ref](``[ref]``).  REFRESHED 2026-08-03 to
``[ref]`` addendum **A-7 -- contract v2 (W4)**, per A-7.8 item 1, as a
dated addendum with superseded wording quoted in place (``[ref]`` Sec.8.6).
Record: ``[ref]``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from fractions import Fraction

import numpy as np

# --------------------------------------------------------------------------------------
# paths
# --------------------------------------------------------------------------------------

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))          # numerics/
DATA = os.path.join(ROOT, "data")
DOCS = os.path.join(ROOT, "docs")

# --- reproduction package: shared model data lives in the topical folders ------
_PKG = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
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
N_COORDS = 262           # SP-3 Sec.9.1: index 0 = S, 1..3 = T_1..T_3, 4..261 = F_1..F_258
IDX_S = 0
IDX_T = (1, 2, 3)
IDX_PHI0 = 4

#: the contract this evaluator is pointed at.  SP-3 A-7.8 item 1: "Neither may be silently
#: re-pointed."  Asserted in ``load_sp3``; a re-issue must move this literal deliberately.
SP3_CONTRACT_SHA16 = "7ca5382fabde107d"
  # digest of the deposited copy; the prose provenance fields were
  # neutralised for public release, no numeric content was changed
SP3_CONTRACT_TAG = "contract v2 -- W4"

#: C-9a: the BINDING 12-row ordering of the threshold array c_a^{(j)}, the level vector k_a, the
#: couplings g_a^2 = 1/Re f_a and every reported Re f_a vector (SP-3 A-7.2 / [ref] MF-1).
THRESHOLD_ROW_ORDER = (
    "U(1)_1", "U(1)_2", "U(1)_3", "U(1)_4", "U(1)_5", "U(1)_6", "U(1)_7", "U(1)_8",
    "SU(4)_hid", "SU(3)_hid", "SU(3)_c", "SU(2)_L",
)


class AdoptedRuleMismatch(RuntimeError):
    """C-10 (iv): the loader REFUSES TO RUN when the adopted-rule tag does not match."""


class ContractMismatch(RuntimeError):
    """The frozen contract on disk is not the one this evaluator is pointed at."""


def phi_index(i: int) -> int:
    """Coordinate index of F_i (i = 1..258), per the binding ordering of SP-3 Sec.9.1."""
    if not 1 <= i <= N_FIELDS:
        raise ValueError(f"field index {i} out of range")
    return IDX_PHI0 + (i - 1)


# --------------------------------------------------------------------------------------
# modular weights -- ADOPTED RULE W4, columns bound BY HEADER TAG (C-10)
# --------------------------------------------------------------------------------------
#
# SUPERSEDED BEHAVIOUR, QUOTED IN PLACE [ref].  Until 2026-08-03 this module read
#
#       n_beta[idx]  = _frac_triple(cells[7])
#       n_alpha[idx] = _frac_triple(cells[9])
#
# i.e. it bound its weight columns BY POSITION.  Run unchanged against the regenerated W4 table
# those two lines rebind  W4 -> n_beta  and  W1(beta) -> n_alpha:  the adopted numbers arrive under
# the wrong name and the audit column is silently displaced.  SP-3 A-7.3 measured exactly this on
# the generator side.  Columns are now located by their HEADER TAG and the tag is ASSERTED against
# data/sp3_vf_terms.json::assembly_contract.adopted_weight_rule before a single row is parsed.

#: the four candidate rules the frozen table prints, keyed by the tag each column header carries.
#: The header text is matched, not the position; ``ADOPTED`` is part of the adopted column's header
#: and is deliberately NOT part of the match key -- the contract supplies the full header string.
WEIGHT_RULE_HEADERS = {
    "W4":       "W4 (ADOPTED) n_I^(a)",
    "W1_beta":  "W1 (beta) SUPERSEDED n_I^(a)",
    "W1_alpha": "W1 (alpha) n_I^(a)",
    "W2":       "W2 n_I^(a)",
}


def _frac_triple(s: str):
    s = s.strip().lstrip("(").rstrip(")")
    return tuple(Fraction(x.strip()) for x in s.split(","))


def _norm_header(cell: str) -> str:
    """Strip markdown emphasis and collapse whitespace, so a header can be compared to the JSON."""
    return re.sub(r"\s+", " ", cell.replace("*", "").strip())


def weight_table_columns(path=None):
    """Return {normalised header -> column index} for the single 258-row weight table.

    Raises if the file carries more than one such header row: a second table would make a
    positional binding ambiguous and a header binding non-unique.
    """
    path = path or _D("mssm61_matter_modular_weights.md")
    headers = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("| field |"):
                headers.append([_norm_header(c) for c in line.strip().strip("|").split("|")])
    if len(headers) != 1:
        raise ValueError(f"expected exactly 1 weight-table header row, found {len(headers)}")
    cols = {}
    for i, h in enumerate(headers[0]):
        cols.setdefault(h, i)
    return cols, headers[0]


def load_modular_weights(adopted_rule: str = "W4", sp3: dict = None):
    """Return (weights, sectors, fp_labels, reps, c10) with columns bound by header tag.

    ``weights`` maps each of the four printed rules (``W4``, ``W1_beta``, ``W1_alpha``, ``W2``) to
    ``{field index 1..258 -> 3-vector of Fractions}``.  ``weights[adopted_rule]`` is the column
    every consumer must use.

    **C-10**, clause by clause:
      (i)   the adopted rule is an EXPLICIT switch (this argument), not a hard-coded column name;
      (ii)  the column is located BY ITS HEADER TAG, never by position;
      (iii) the tag is ASSERTED against ``adopted_weight_rule.tag`` in the frozen contract;
      (iv)  the loader REFUSES TO RUN on mismatch (``AdoptedRuleMismatch``);
      (v)   the marker ``WEIGHT_RULE_W4_ADOPTED`` is emitted (in the returned ``c10`` block).
    """
    path = _D("mssm61_matter_modular_weights.md")
    sp3 = load_sp3() if sp3 is None else sp3
    spec = sp3["assembly_contract"]["adopted_weight_rule"]

    # ---- (iii)/(iv) the tag assertion, BEFORE anything is parsed --------------------------
    if adopted_rule != spec["tag"]:
        raise AdoptedRuleMismatch(
            f"C-10: this loader was asked for rule {adopted_rule!r} but the frozen contract "
            f"data/sp3_vf_terms.json adopts {spec['tag']!r}.  Refusing to run.  "
            "The adopted rule is an input to Stage 4, not an implementation choice."
        )
    cols, header_row = weight_table_columns(path)
    want = _norm_header(spec["column_header_in_the_weight_table"])
    if want not in cols:
        raise AdoptedRuleMismatch(
            f"C-10: the contract names the column {want!r}; the weight table's header row is "
            f"{header_row!r}.  The column is absent or has been renamed.  Refusing to run."
        )
    if _norm_header(WEIGHT_RULE_HEADERS[adopted_rule]) != want:
        raise AdoptedRuleMismatch(
            f"C-10: this loader's header literal for {adopted_rule!r} is "
            f"{WEIGHT_RULE_HEADERS[adopted_rule]!r} but the contract names {want!r}."
        )
    idx_of = {}
    for rule, head in WEIGHT_RULE_HEADERS.items():
        h = _norm_header(head)
        if h not in cols:
            raise AdoptedRuleMismatch(f"C-10: weight column {h!r} ({rule}) absent from the table")
        idx_of[rule] = cols[h]

    weights = {rule: {} for rule in WEIGHT_RULE_HEADERS}
    sectors, fps, reps = {}, {}, {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("| F_"):
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            idx = int(cells[0][2:])
            sectors[idx] = cells[1]
            fps[idx] = cells[2]
            reps[idx] = cells[5]
            for rule, col in idx_of.items():
                v = _frac_triple(cells[col])
                weights[rule][idx] = v
                # every vector column is followed by its own printed Sum: check it, per column
                if Fraction(cells[col + 1]) != sum(v):
                    raise ValueError(f"{rule} sum mismatch on F_{idx}")
    for rule, w in weights.items():
        if len(w) != N_FIELDS:
            raise ValueError(f"expected {N_FIELDS} rows in column {rule}, got {len(w)}")

    # ---- I-22 counterpart: re-derive the 180-row mover set against the SUPERSEDED column ----
    per_plane = [i for i in range(1, N_FIELDS + 1)
                 if weights["W4"][i] != weights["W1_beta"][i]]
    sum_movers = [i for i in range(1, N_FIELDS + 1)
                  if sum(weights["W4"][i]) != sum(weights["W1_beta"][i])]
    expected = int(spec["what_it_moved"]["rows_moved"])
    if len(per_plane) != expected or len(sum_movers) != expected:
        raise AdoptedRuleMismatch(
            f"C-10/I-22: the contract states {expected} mover rows; this table gives "
            f"{len(per_plane)} per-plane movers and {len(sum_movers)} Sum_a n movers.  "
            "Refusing to run on a table whose mover set does not match the adopted rule."
        )
    if set(per_plane) != set(sum_movers):
        raise AdoptedRuleMismatch(
            "C-10/I-22: the per-plane mover set differs from the Sum_a n mover set ([ref] M3 "
            "requires them to be IDENTICAL)."
        )
    by_label = {}
    for i in per_plane:
        by_label[sectors[i]] = by_label.get(sectors[i], 0) + 1

    c10 = {
        "marker": spec["marker"],
        "tag_requested": adopted_rule,
        "tag_in_contract": spec["tag"],
        "tag_asserted": True,
        "column_header_bound": want,
        "column_index_found_at": idx_of[adopted_rule],
        "binding": "BY HEADER TAG (never by position)",
        "columns_present": {r: idx_of[r] for r in idx_of},
        "mover_rows_vs_W1_beta": len(per_plane),
        "mover_rows_expected": expected,
        "mover_set_per_plane_equals_sum_set": True,
        "movers_by_sector_label": dict(sorted(by_label.items())),
        "refuses_to_run_on_mismatch": True,
    }
    if c10["marker"] != "WEIGHT_RULE_W4_ADOPTED":
        raise AdoptedRuleMismatch(f"C-10(v): unexpected marker {c10['marker']!r}")
    return weights, sectors, fps, reps, c10


# --------------------------------------------------------------------------------------
# per-field U(1)^8 charges and non-abelian reps  (Stage-0 ground-truth spectrum)
# --------------------------------------------------------------------------------------

_RAW_ROW = re.compile(
    r"^\s*(\d+)\s*\(([^)]*)\)_([lr])\s+U\(1\)\s*:\s*\(([^)]*)\)\s*(F_\d+|bF_\d+)?\s*$"
)


def load_charges():
    """Return (q, rep) keyed by field index 1..258.

    ``q[i]`` is the length-8 tuple of U(1) charges (Fractions), orbifolder's own normalization,
    paired with the SP-2 level vector from the same generators.  ``rep[i]`` is the signed
    (SU(4)_hid, SU(3)_hid, SU(3)_c, SU(2)_L) tuple; a negative entry denotes the conjugate rep.

    Only the left-chiral (``_l``) rows carrying an ``F_n`` label are used -- Basis C, 258 rows.
    """
    path = _D("mssm61_raw_block.txt")
    q, rep = {}, {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = _RAW_ROW.match(line)
            if not m or m.group(3) != "l" or not m.group(5) or m.group(5).startswith("b"):
                continue
            idx = int(m.group(5)[2:])
            rep[idx] = tuple(int(x) for x in m.group(2).split(","))
            q[idx] = tuple(Fraction(x.strip()) for x in m.group(4).split(","))
    if len(q) != N_FIELDS:
        raise ValueError(f"expected {N_FIELDS} labelled _l rows, got {len(q)}")
    return q, rep


# --------------------------------------------------------------------------------------
# frozen JSON deliverables
# --------------------------------------------------------------------------------------

def load_sp1():
    with open(_D("sp1_map.json"), encoding="utf-8") as fh:
        return json.load(fh)


def load_sp2():
    with open(_D("sp2_vd.json"), encoding="utf-8") as fh:
        return json.load(fh)


_SP3_CACHE = {}


def load_sp3(check_sha: bool = True):
    """The frozen SP-3 contract, with its sha256(16) asserted (SP-3 A-7.8 item 1)."""
    path = _D("sp3_vf_terms.json")
    if path in _SP3_CACHE:
        return _SP3_CACHE[path]
    raw = open(path, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()[:16]
    if check_sha and sha != SP3_CONTRACT_SHA16:
        raise ContractMismatch(
            f"this evaluator is pointed at contract sha256(16) {SP3_CONTRACT_SHA16} "
            f"({SP3_CONTRACT_TAG}); the file on disk is {sha}.  Refusing to run: "
            "SP-3 A-7.8 item 1 forbids a silent re-point."
        )
    d = json.loads(raw.decode("utf-8"))
    d["_sha256_16"] = sha
    _SP3_CACHE[path] = d
    return d


# --------------------------------------------------------------------------------------
# assembled, numeric model data
# --------------------------------------------------------------------------------------

class ModelData:
    """Everything the evaluator needs, in numeric form, with its provenance recorded."""

    def __init__(self, adopted_rule: str = "W4"):
        self.sp1 = load_sp1()
        self.sp2 = load_sp2()
        self.sp3 = load_sp3()

        # ---- C-10: explicit switch, header-tag binding, tag assertion, refuse-on-mismatch ----
        weights, sectors, fps, reps_md, c10 = load_modular_weights(adopted_rule, self.sp3)
        self.adopted_rule = adopted_rule
        self.C10 = c10
        self.weight_marker = c10["marker"]                 # WEIGHT_RULE_W4_ADOPTED
        #: branch (beta) stays adopted; W4 is applied on the SAME branch-selected sector, so U17 is
        #: neither reopened nor resolved by the rule switch (weight-table addendum, A-4).
        self.branch = "beta"

        chosen = weights[adopted_rule]
        self.weights_all_rules = weights                   # audit columns, never used for physics
        self.n = np.array(
            [[float(chosen[i][a]) for a in range(3)] for i in range(1, N_FIELDS + 1)]
        )                                              # (258, 3)
        self.n_exact = [tuple(chosen[i]) for i in range(1, N_FIELDS + 1)]
        self.sectors = [sectors[i] for i in range(1, N_FIELDS + 1)]
        self.fp_labels = [fps[i] for i in range(1, N_FIELDS + 1)]

        # ---- C-9a: the 12-row threshold ordering, asserted AT LOAD TIME, before any evaluation --
        binding = tuple(self.sp3["assembly_contract"]["threshold_row_ordering"]["binding_order"])
        if THRESHOLD_ROW_ORDER != binding:
            raise AdoptedRuleMismatch(
                "C-9a: this implementation's threshold row labels "
                f"{THRESHOLD_ROW_ORDER} do not equal the contract's binding order {binding}"
            )
        self.threshold_row_order = THRESHOLD_ROW_ORDER
        self.C9a = {"labels": list(THRESHOLD_ROW_ORDER), "n_rows": len(THRESHOLD_ROW_ORDER),
                    "asserted_against_contract": True, "asserted_at": "load time", "pass": True}

        q, rep = load_charges()
        self.q = np.array(
            [[float(q[i][m]) for m in range(8)] for i in range(1, N_FIELDS + 1)]
        )                                              # (258, 8)
        self.q_exact = [tuple(q[i]) for i in range(1, N_FIELDS + 1)]
        self.rep = [rep[i] for i in range(1, N_FIELDS + 1)]
        self.is_singlet = np.array([all(abs(r) == 1 for r in rr) for rr in self.rep])

        # SP-2 Sec.3.1 (as amended by Gate SP blocking B1): k = 2 (t. t), k_X = 80.
        self.levels_u1 = np.array(
            [float(Fraction(x)) for x in self.sp2["B_u1_levels"]["level_matrix_diag"]]
        )
        # SP-2 Sec.3.1: k_a = 1 for the four non-abelian factors.
        self.levels_nonabelian = np.ones(4)
        # SP-2 Sec.2.2 / kahler_sector_geometric Sec.3.2:  delta_GS^X = Tr Q_X/(96 pi^2) = 5/pi^2.
        self.delta_GS_X = float(self.sp2["E_VD_assembled"]["delta_GS_X_value"])

        self.markers = {
            # MF-7 ([ref], 2026-08-03): the NA-1 marker is CARRIED by the contract but was
            # emitted by neither implementation.  Read here from the frozen JSON so that
            # gates.na1_marker quotes the contract's own text rather than a paraphrase.
            "V_D_NONABELIAN_CONVENTION_NA1_SCOPED":
                self.sp3["assembly_contract"]["domain_gates"]["machine_readable_markers"][
                    "V_D_NONABELIAN_CONVENTION_NA1_SCOPED"],
            "W_EXC_ABSENT_IN_REGIME_O":
                self.sp3["U23_wiring"]["regime_O"]["absence_marker"],
            "KAHLER_CONE_WALLS_NOT_TESTABLE_IN_REGIME_O":
                "SP-3 Sec.9.5 [A13]: the cone walls are regime-G statements in (u_L, u_P); "
                "Im xi_A = c_A Z_A |phi_A|^2 (1+...) carries U5(ii), so they cannot be tested "
                "in regime O.  'Cannot be run, here is why' IS a gate result (charter Sec.1.6).",
        }

    # ---------------- self-test against frozen invariants ----------------

    def selftest(self):
        out = {}
        # (1) Tr Q_X = 480, Tr Q_m = 0 (m >= 2), dimension-weighted -- SP-2 A_spectrum_invariants.
        def dim(rr):
            d = 1
            for r in rr:
                d *= abs(r)
            return d
        tr = [sum(float(self.q_exact[i][m]) * dim(self.rep[i]) for i in range(N_FIELDS))
              for m in range(8)]
        out["TrQ"] = tr
        out["TrQ_X_is_480"] = abs(tr[0] - 480.0) < 1e-9
        out["TrQ_others_zero"] = all(abs(t) < 1e-9 for t in tr[1:])
        # (2) 135 non-abelian singlets, 3 with q_X = 0 (F_52, F_68, F_84)  -- SP-2 Sec.C.
        sing = [i + 1 for i in range(N_FIELDS) if self.is_singlet[i]]
        out["n_singlets"] = len(sing)
        out["qX_zero_singlets"] = [f"F_{i}" for i in sing if self.q_exact[i - 1][0] == 0]
        # (3) the Sum_a n census.
        #
        # SUPERSEDED UNDER CONTRACT v1 / W1(beta), QUOTED IN PLACE [ref]:
        #     "Sum_a n_a = -2 on ALL twisted, -1 on all untwisted"
        # That is FALSE under the adopted rule W4 and this check is the reason to say so out loud:
        # W4 assigns n_a = 0 (not -1) on a plane the sector leaves FIXED, so the four populated
        # N=2 labels move from -2 to -1.  Under W4 the census is
        #     Sum_a n = -2 on the N=1 label T(2,2) (63 rows) and -1 on the other 195
        #     (15 untwisted + the 180 movers T(0,1) 33, T(0,2) 48, T(1,2) 54, T(2,1) 45).
        sums = [sum(self.n_exact[i]) for i in range(N_FIELDS)]
        untw = [i for i in range(N_FIELDS) if self.sectors[i] == "U"]
        n1 = [i for i in range(N_FIELDS) if self.sectors[i] == "T(2,2)"]
        out["n_untwisted"] = len(untw)
        out["untwisted_sum_minus1"] = all(sums[i] == -1 for i in untw)
        out["n_N1_label_T(2,2)"] = len(n1)
        out["N1_sum_minus2"] = all(sums[i] == -2 for i in n1)
        out["N2_and_untwisted_sum_minus1"] = all(
            sums[i] == -1 for i in range(N_FIELDS) if i not in n1
        )
        out["sum_census"] = {str(s): sums.count(s) for s in sorted(set(sums))}
        out["W4_movers_vs_W1beta"] = self.C10["mover_rows_vs_W1_beta"]
        # (4) SP-2 level vector, k_X = 80.
        out["levels_u1"] = list(self.levels_u1)
        out["k_X_is_80"] = self.levels_u1[0] == 80.0
        # (5) 360 trilinears, 356 surviving.
        terms = self.sp3["terms"]
        out["n_terms"] = len(terms)
        out["n_surviving"] = sum(
            1 for t in terms if t["amplitude_status"].startswith("NONZERO")
        )
        # (6) charge-matrix rank 8 over the singlets  -- SP-2 Sec.C.
        Qs = self.q[self.is_singlet]
        out["singlet_charge_rank"] = int(np.linalg.matrix_rank(Qs, tol=1e-9))
        # (7) Z_I at the modular-canonical isotropic point 2 Im T = 4.010424 must reproduce the
        #     THIRD-partition collapse the W4 addendum states: 0.249350 on {U + the 180 N=2
        #     movers} and 0.062176 on T(2,2).  This is the one place the rule switch is visible
        #     as a NUMBER inside this loader.
        y = np.full(3, 4.010424)
        Z = np.exp(self.n @ np.log(y))
        out["Z_I_distinct_values"] = sorted({round(float(z), 6) for z in Z})
        out["Z_I_partition"] = {
            "low_0.062176_count": int(np.sum(np.abs(Z - 0.062176) < 5e-7)),
            "high_0.249350_count": int(np.sum(np.abs(Z - 0.249350) < 5e-7)),
        }
        out["Z_I_collapse_matches_W4"] = (
            out["Z_I_distinct_values"] == [0.062176, 0.24935]
            and out["Z_I_partition"]["low_0.062176_count"] == 63
            and out["Z_I_partition"]["high_0.249350_count"] == 195
        )
        out["ALL_PASS"] = (
            out["TrQ_X_is_480"] and out["TrQ_others_zero"] and out["n_singlets"] == 135
            and out["qX_zero_singlets"] == ["F_52", "F_68", "F_84"]
            and out["untwisted_sum_minus1"] and out["N1_sum_minus2"]
            and out["N2_and_untwisted_sum_minus1"] and out["n_N1_label_T(2,2)"] == 63
            and out["k_X_is_80"] and out["n_terms"] == 360 and out["n_surviving"] == 356
            and out["singlet_charge_rank"] == 8 and out["n_untwisted"] == 15
            and out["W4_movers_vs_W1beta"] == 180 and out["Z_I_collapse_matches_W4"]
        )
        return out


if __name__ == "__main__":
    md = ModelData()
    for k, v in md.selftest().items():
        print(f"{k:32s} {v}")
    print(f"{'C10':32s} {md.C10}")
