# Reproduction package — *A selection-rule and decoupling audit of a heterotic MSSM-like Z3 x Z3 vacuum*

**Author:** Navid Ardakanian (independent researcher) — <n.ardakanian@gmail.com>

This is the data-and-code deposit for the paper. It contains the model input, the raw
constructor output, the derived spectrum and operator tables, the U(1) and hypercharge
data, the 77-model catalogue re-extraction, the numerical potential code, and every
analysis script that produces a number printed in the paper. **Nothing here reads
anything outside this directory.**

The deposit exists because the manuscript's central claims are computational. It is
intended to let a referee re-derive them without re-implementing anything: the entry
points are listed in [§4](#4-what-reproduces-what) with the result each one establishes.

---

## 1. Software required

| | |
|---|---|
| Python | 3.10 or later (developed on 3.12) |
| Python packages | `numpy`, `scipy`, `sympy` — nothing else; no package needs installing beyond these |
| the constructor | **orbifolder 1.2.1** (Nilles, Ramos-Sánchez, Vaudrevange, Wingerter, [arXiv:1110.5229](https://arxiv.org/abs/1110.5229)), GPL v3 |

`orbifolder` is needed **only** to regenerate the raw tool output from scratch. Every
script in `scripts/` and `numerics/` runs against the deposited raw output and needs
Python alone.

### Rebuilding the constructor

The runs recorded here were made in a container built from the unmodified
orbifolder 1.2.1 source tree with this `Dockerfile`:

```dockerfile
FROM ubuntu:22.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
    build-essential autoconf automake libtool libgsl-dev libboost-all-dev \
    && rm -rf /var/lib/apt/lists/*
COPY . /orbifolder
WORKDIR /orbifolder
RUN autoreconf -fi || true
RUN ./configure
RUN make -j$(nproc)
CMD ["bash"]
```

Build it in the root of the unpacked orbifolder 1.2.1 distribution; the binary lands at
`/orbifolder/src/orbifolder/orbifolder`.

The two input files every run was driven against — the 77-model catalogue
`Z3xZ3_1_1-1WL-77PatricksModels.txt` and the geometry file
`Geometry/Geometry_Z3xZ3_1_1.txt` — are **redistributed unmodified** in
[`catalogue/orbifolder_distribution/`](catalogue/orbifolder_distribution/), together
with the orbifolder `COPYING` (GPL v3) and `AUTHORS`. They are the work of the
orbifolder authors, not of this paper's author; see
[`catalogue/orbifolder_distribution/NOTICE.md`](catalogue/orbifolder_distribution/NOTICE.md)
for attribution and licence, and [`catalogue/PROVENANCE.md`](catalogue/PROVENANCE.md)
for how they were used.

With those two files, a build of the tool, and the deposited command files, every run
recorded in this package can be reproduced from scratch.

A driver that reproduces every per-model run of the catalogue is at
`scripts/run_orbifolder_hypercharge.sh` (needs Docker and the image above). The command
files it writes are deposited alongside every output, so each run can also be replayed
by hand.

---

## 2. Layout

```
spectrum/     the model's raw spectrum and the derived per-state tables
u1_charges/   the eight U(1) generators, levels, and the hypercharge embedding
operators/    the 360 renormalizable trilinears and the hidden mass operators
catalogue/    the 77-model re-extraction, the four flavour filters, and the
              redistributed orbifolder model + geometry input files (GPL v3)
numerics/     the twin implementations of V = V_F + V_D, and the flat-direction loci
scripts/      every analysis script and every table generator, runnable from scripts/
output/       regenerated artefacts land here, never over the deposited copies
```

### `spectrum/`

| file | what it is |
|---|---|
| `mssm61_raw_block.txt` | the **verbatim orbifolder 1.2.1 print-out** for this model in vev-configuration `TestConfig1`: gauge banner, the anomalous-trace line, the eight U(1) generators, the SUMMARY block, and the DETAIL block giving every one of the 516 listed states with its representation, chirality tag, eight U(1) charges, label and 16-component shifted left-moving weights |
| `mssm61_matter_modular_weights.md` | one row per left-chiral multiplet `F_1 … F_258`: sector, fixed-point/fixed-torus label, localisation `(n1..n6)`, untwisted plane, representation under `SU(4)_hid x SU(3)_hid x SU(3)_c x SU(2)_L`, and four modular-weight assignments with their per-plane sums |
| `sp1_map.json` | the 258 field roles and the 81 twisted classes, with the invariant checks the map passes |
| `hidden_matter_table.md` | the hidden-sector content by factor and representation |
| `CONVENTIONS.md` | **the chirality basis, the trace conventions, and which selection rules the enumeration actually applied**, stated once: which half of the CPT-doubled 516-entry listing is kept and why `Tr Q_anom = 480` fixes it; and the geometry file's own declaration of five non-R and **zero R** symmetries, which is why the census is over-inclusive and every rank read off it is an upper bound |

### `u1_charges/`

| file | what it is |
|---|---|
| `sp2_vd.json` | the eight U(1) generators as exact rationals, their levels `k_m = 2 t_m·t_m`, the Gram matrix, the full charge matrix over the 258 multiplets, and the D-term structure |
| `orbifolder_confirm/cmd_su5roots.txt`, `out_su5roots.txt` | the command file and the **raw output** of the confirmation run: `analyze config print SU(5) simple roots` on this model in orbifolder 1.2.1, printing the tool's own hypercharge generator, the four SU(5) origin roots, and the Standard-Model configuration spectrum |
| `superseded_fit/hypercharge_identification.json` | the **superseded** anomaly-blind least-squares embeddings for all 77 models. Deposited so that the correction can be audited, not because any result rests on it; every result in the paper uses the derived embedding instead. See [§5](#5-a-superseded-file-and-why-it-is-here) |

### `operators/`

| file | what it is |
|---|---|
| `trilinear_classification_360.json` | **all 360 gauge-invariant renormalizable trilinears** with their field labels, plus the up-type / down-type / lepton-type classification and the census |
| `sp3_vf_terms.json` | the same 360 terms carrying, per term: legs, sectors, fixed-point labels, canonical locus, representations, per-leg modular weights under four rules, required plane-factor form weights, dressing class, and amplitude status — this is the file the numerical potential is built from |
| `stage2b_hidden_mass.json` | the hidden-sector mass-operator incidence lists for `SU(4)_hid`, `SU(3)_hid` and the sextets |
| `orbifolder_couplings/` | the command files and **raw outputs** of the coupling runs: state labels, the trilinear scan, all trilinears, and the four- and five-point up-type searches |

The four terms that vanish identically by `eps_abc` antisymmetry are carried in the list
rather than deleted, so that the selection-rule count and the amplitude count stay
separately auditable; `scripts/sextet_legs.py` and `scripts/one_leg_check.py` read them
off directly.

### `catalogue/`

| file | what it is |
|---|---|
| `orbifolder_output/MSSM*/` | per model, the command file and the **raw output** of the gauge-group, U(1)-generator, simple-root, anomaly and SU(5) runs — 77 models |
| `orbifolder_raw_output.txt.gz` | the verbatim 77-model catalogue print-out in `TestConfig1` (gzip; 40 MB uncompressed) |
| `route1_hypercharge.json` | route 1 — the constructor's own SU(5) analysis, parsed to exact rationals, with the 13-condition battery per model |
| `route2_hypercharge.json` | route 2 — the same embedding reconstructed **offline over the rationals** from the `E8 x E8` root system, without reading the tool's answer |
| `hypercharge_corrected.json` | the adopted per-model embeddings, both routes agreeing on all 77 |
| `sm_identification_corrected.json` | the corrected observable-factor identification (16 models had the wrong observable pair recorded) |
| `prefilter_corrected.json`, `filter_diff.json` | the four flavour filters at the derived embeddings, and the diff against the superseded run |
| `phaseB_readjudication.json` | the coupling-level re-adjudication of the three near-miss models |
| `tables/table_hypercharge.md`, `tables/table_filters.md` | the two per-model tables |
| `inputs/` | the parsed 77-model spectra (gzip), the observable identification, and the superseded filter table kept for the diff |
| `near_miss_couplings/MSSM{27,45,49}/` | raw coupling output for the three near misses |
| `orbifolder_distribution/` | the **model and geometry input files**, redistributed unmodified from orbifolder 1.2.1 under GPL v3, with `COPYING`, `AUTHORS` and `NOTICE.md` |
| `PROVENANCE.md` | where the model file comes from and how the runs were driven |

### `numerics/`

| path | what it is |
|---|---|
| `code/stage4_impl_A/`, `code/stage4_impl_B/` | **two independent implementations** of `V = V_F + V_D` over the 262 coordinates `{S, T_1, T_2, T_3} u {Phi_I}_258`, written separately from one specification |
| `code/twin_comparison/` | the random-point battery (203 points, 15 families) and the comparison harness that gates the two against each other, plus the Hessian cross-comparison |
| `code/stage5/` | the flat-direction search, refinement, classification, saddle analysis and table generation |
| `data/stage5/loci.npz` | the **36 refined loci** as `(36, 262)` complex coordinates, with `classify_B_loci.json` carrying the per-locus tags and measured residuals |
| `data/stage4_implB_results.json`, `data/stage5_hessB_results.json` | the sealed test-point values, the twelve domain gates, the ten cross-checks and the Hessian spectra |

The two implementations share **no code**: implementation B refuses to run unless the
operator file's `sha256(16)` matches its pinned digest, so a silent re-point is
impossible. The pinned digest in this deposit is `7ca5382fabde107d` — see
[§5](#5-a-superseded-file-and-why-it-is-here).

---

## 3. Running it

```bash
cd scripts
python verify_all.py          # runs the load-bearing checks and asserts the paper's numbers
```

Any individual script runs the same way and is read-only on the deposit:

```bash
cd scripts
python su5_hypercharge.py
python rerun_filters.py
```

Regenerated artefacts are written to `output/`, never over the deposited copies, so a
re-run can be diffed against what was deposited.

---

## 4. What reproduces what

Run each from `scripts/` unless noted.

### Re-deriving the deposited tables from the raw output

Four of the deposited tables are *derived*: the 258-row modular-weight table, the field-role
map, the U(1)/`V_D` data and the 360-term operator table. Their generators are deposited too,
so nothing in the chain from raw constructor output to final number is missing.

| script | what it establishes |
|---|---|
| `regenerate_tables.py` | **one command**: runs all five generators below and diffs each regenerated table against the deposited copy, comparing keys, list lengths and every number (~3 min) |
| `parse_mssm61_raw.py` | parses `spectrum/mssm61_raw_block.txt`: 516 listed states, 258 left-chiral, the sector and multiplicity histograms |
| `stage3b_matter_kahler.py` | emits the 258-row modular-weight table, with its invariant checks |
| `sp1_blowup_matter_map.py` | emits the field-role and twisted-class map with its invariant battery |
| `sp2_vd.py` | emits the eight U(1) generators, the charge matrix, the levels and the `V_D` structure |
| `sp3_extract.py` | emits the 360 trilinears with per-term sectors, loci, weights and amplitude status |

### The spectrum and its chirality basis

| script | what it establishes |
|---|---|
| `mssm61_parse.py` | parses `spectrum/mssm61_raw_block.txt`: 516 listed states, 258 left-chiral; the eight generators reproduce all printed charges exactly over Q |
| `anomaly_matrix.py` | `Tr Q_m = (480, 0, …, 0)` dimension-weighted over the 258; the six-type mixed anomaly matrix; exactly one non-zero row |
| `cubic_anomaly_tensor.py` | the **full 120-component** `Tr(Q_m Q_n Q_p)`; the factorisation `A_mnp = d_m C_np + d_n C_mp + d_p C_mn`; `C_nn = (1600, 240, 5360, 418080, 14560, 33600, 800, 1200)`; the anomaly-free subspace is exactly seven-dimensional |
| `sector_map.py` | the sector and fixed-point label map used by every role assignment |

### The hypercharge embedding (App. C)

| script | what it establishes |
|---|---|
| `su5_hypercharge.py` | rebuilds the gauge root system from the `E8 x E8` lattice, identifies the observable `SU(3)_c x SU(2)_L` by their action on a `(1,1,3,2)` state, enumerates the twelve admissible fourth SU(5) simple roots, and reduces to the unique surviving hypercharge |
| `verify_true_Y.py` | prints `beta_Y = (0, -1/6, 0, 0, 1/28, -1/84, 1/20, 1/30)` and the lattice vector `t_Y`, and runs the full battery: `t_Y·t_Y = 5/6`, `k_Y = 5/3`, Green–Schwarz orthogonality, `Tr Y = Tr Y^3 = Tr Y T(G)^2 = 0`, net chirality `(3,3,3,3,3)` |
| `hypercharge_unconditional.py` | the **tangency argument**: the quadric meets the line in `53868 t^2 = 0`, discriminant exactly zero, one solution; and the explicit non-uniqueness witness `beta* = (0, -1/4, 0, 0, 0, 0, -3/20, 1/60)` showing what the quark-sector input is needed for |
| `traces_and_conventions.py` | the three inequivalent traces of `spectrum/CONVENTIONS.md`, side by side |
| `u1_charges/orbifolder_confirm/out_su5roots.txt` | the tool's own answer, for comparison: an identical generator and the four SU(5) origin roots, all in the second `E8` |

### The operator census (§ trilinears, App. D)

| script | what it establishes |
|---|---|
| `appendixD_census.py` | the Appendix-D operator census: **28 distinct classes** at the corrected embedding (21 at the superseded one, printed alongside), and exactly **one** `H_u Q u^c` class |
| `reclassify_360.py` | re-derives the role of every leg of all 360 terms from gauge structure plus hypercharge, under either embedding |
| `sextet_legs.py` | **zero** trilinears contain two sextets |
| `one_leg_check.py` | `F_5` appears in exactly one trilinear |
| `vev_leg_charges.py` | the hidden-mass-operator incidence table with the charge of every vev-carrying leg |
| `uptype_channels_betaY.py`, `fourpoint_roles_betaY.py` | the up-type channels at renormalizable order, and the higher-point role assignments |
| `sweep_alpha_era_roles.py` | the role sweep: net `(Q, u^c, d^c, L, e^c) = (3,3,3,3,3)`; **no** `u^c d^c d^c` trilinear anywhere in the census |

### The decoupling obstruction (§ decoupling, § rank)

| script | what it establishes |
|---|---|
| `rank_under_Y_preserving.py` | the structural rank ceilings: `(<=9, <=1)` under the hidden-singlet condition, `(<=6, 0)` under the additional hypercharge-preserving condition; `SU(3)_hid` at rank 0 gives `sum T = 13`, `b_L = -4` |
| `su3_higgsing_and_bL.py` | the `SU(3)_hid` mass matrix and its beta-function consequences |
| `singlet_Y_balance.py` | the hypercharge balance over the hidden-neutral singlets, read against the confirmation run's own spectrum |

### The positivity theorem and the numerics (§ numerics, § flat, App. B)

| script | what it establishes |
|---|---|
| `floor_2p8.py` | the matter-corrected floor, closed form `3 sqrt2 - 7/2 = 0.7426406871192857` |
| `check_2p8_2p12.py`, `scan_2p8_positivity.py` | the positivity inequality and its scan |
| `schur_positivity.py`, `schur_min_eig.py` | the Schur complement is positive definite at every matter value; the smallest measured minimum eigenvalue of the full metric over the loci is `6.9e-3` |
| `audit_locus_support.py` | which of the 258 matter labels carry support at each of the 36 loci |
| `stueckelberg_check.py` | the moduli rank is **8 before and after quotienting the gauge orbits**, over all 6 patch loci — i.e. the Stückelberg direction is not counted as a physical modulus |
| `numerics/code/stage4_impl_A/run_stage4_A.py` | implementation A: loader self-test, ten cross-checks, twelve domain gates, three sealed test points, analytic-gradient verification |
| `numerics/code/stage4_impl_B/run_implB.py` | implementation B, independently, with the digest and weight-rule pinned as explicit switches (~4 min) |
| `numerics/code/twin_comparison/battery_compare_v2.py` | the twin comparison over 203 battery points in 15 families: worst gated relative deviation `4.9e-14` against a `1e-10` acceptance, `V` agreeing to `7.2e-16` and the gradient to `8.3e-16` |
| `numerics/code/twin_comparison/run_gate5.py` | the Hessian cross-comparison: kernel dimensions and eigenvalue-sign censuses at every point |

### The 77-model catalogue (§ catalog)

Run in this order; each writes to `output/`.

| step | script | what it establishes |
|---|---|---|
| 1 | `route1_extract.py` | route 1 over all 77 models: parses each per-model SU(5) run, 13-condition battery — **77/77 pass** |
| 2 | `route2_su5.py` | route 2 over all 77 models: the embedding rebuilt offline from the root system, without reading the tool's answer (~10 min) |
| 3 | `build_corrected_json.py` | the two routes **agree on all 77 models, 0 disagreements**; 16 observable-factor identifications corrected |
| 4 | `rerun_filters.py` | the four filters at the derived embeddings: **0 of 77 models pass all four**, 64 verdicts move against the superseded run, all 12 former data gaps resolve |
| 5 | `phaseB_readjudicate.py` | coupling-level re-adjudication of MSSM27 / MSSM45 / MSSM49 |
| 6 | `make_tables.py` | regenerates `catalogue/tables/*.md` |

`parse_catalog.py` is the exact-rational parser the first step uses; running it alone
is a self-test over all 77 models.

---

## 5. A superseded file, and why it is here

An earlier version of this work used hypercharge embeddings produced by an
**unconstrained least-squares fit** to the Standard-Model values, with no
anomaly-orthogonality condition imposed anywhere. That fit is wrong: for this model it
differs from the derived embedding by a spurious first-`E8` admixture carrying the
entire anomaly, giving `t_Y·t_1 = -3`, `Tr Y = -36` and `k_Y = 25/6`, and a net chiral
spectrum `(3,6,0,9,-9)` rather than `(3,3,3,3,3)`.

The fit file is deposited at `u1_charges/superseded_fit/hypercharge_identification.json`
so that the correction is auditable end to end — `build_corrected_json.py` and
`rerun_filters.py` both diff against it. **No result in the paper rests on it.**

**The marker `[ref]`.** Some docstrings and some prose fields of the JSON data files
originally pointed at internal working documents of the wider project that are not part
of this deposit. Those pointers are replaced by the marker `[ref]`. It never stands in
for a number, a rule, or a piece of physics — only for a document reference — and no
computation reads it.

Relatedly: the prose provenance fields inside `operators/sp3_vf_terms.json`,
`spectrum/sp1_map.json` and `u1_charges/sp2_vd.json` originally carried pointers to
internal working documents of the wider project. Those pointers are neutralised in the
deposited copies. **No numeric value, key, list length or structural field was
changed** — the deposited files are structurally identical to the originals; only free
text differs. Because implementation B pins the operator file by digest, its pinned
value is the digest of the deposited copy, `7ca5382fabde107d`.

---

## 6. Verified regenerations

Every run below was performed **from inside this package**, with no path reaching
outside it, on Python 3.12.0 / numpy 2.2.4 / scipy 1.15.3 / sympy 1.14.0.

| # | regeneration | result |
|---|---|---|
| 1 | `su5_hypercharge.py` + `verify_true_Y.py` | derives `beta_Y = (0, -1/6, 0, 0, 1/28, -1/84, 1/20, 1/30)` and `t_Y = (0^8 \| -1/3, 1/2, 1/2, 1/3, -1/6, -1/6, 1/6, 1/6)` — **identical to the embedding printed in the paper**, and identical to the generator the tool prints in `u1_charges/orbifolder_confirm/out_su5roots.txt` |
| 2 | `route1_extract.py` → `route2_su5.py` → `build_corrected_json.py` | 77 models, both routes, **77/77 pass the 13-condition battery and the two routes agree on every model**; the regenerated `hypercharge_corrected.json` and `sm_identification_corrected.json` are **byte-identical** to the deposited copies |
| 3 | `rerun_filters.py` | **0 of 77 models pass all four filters**; the regenerated `filter_diff.json` is byte-identical to the deposit and the regenerated `prefilter_corrected.json` differs only in the recorded input path |
| 4 | `appendixD_census.py` | **28 classes** at the corrected embedding, exactly one `H_u Q u^c` class — the Appendix-D census as printed |
| 5 | `cubic_anomaly_tensor.py` | the 120-component tensor factorises exactly; `C_nn = (1600, 240, 5360, 418080, 14560, 33600, 800, 1200)` as printed |
| 6 | `hypercharge_unconditional.py` | `53868 t^2 = 0` with vanishing linear and constant terms, and `beta* = (0, -1/4, 0, 0, 0, 0, -3/20, 1/60)` |
| 7 | `rank_under_Y_preserving.py` | rank ceilings `(<=9, <=1)` and `(<=6, 0)`; `b_L(SU(3)_hid) = -4` at rank 0 |
| 8 | `numerics/code/stage4_impl_B/run_implB.py` | all twelve domain gates, the seven-gate battery and the ten cross-checks pass; the regenerated results file matches the deposited one to floating-point round-off (`~1e-15` relative), the only other difference being the recorded runtime |
| 9 | `numerics/code/stage4_impl_A/run_stage4_A.py` | independently: `C-1 … C-10` all pass, gates pass at all three sealed points, analytic gradients verified against central differences |
| 10 | `numerics/code/twin_comparison/battery_compare_v2.py` | 203 points, worst gated relative deviation `4.9e-14` against the `1e-10` acceptance; `V` to `7.2e-16`, canonical gradient to `8.3e-16` |
| 11 | `phaseB_readjudicate.py`, `make_tables.py` | regenerated `phaseB_readjudication.json` byte-identical to the deposit; both catalogue tables reproduce row for row |
| 12 | `regenerate_tables.py` | all four **derived** tables re-derived from `spectrum/mssm61_raw_block.txt` and the raw coupling run: the 258 weight-table data rows come back **byte-identical**; `sp1_map.json` and `sp2_vd.json` show **zero** structural differences; `sp3_vf_terms.json` shows exactly one, the recorded line number of the weight-table header inside the `.md` file, which moved because the deposited table carries a shorter rewritten header |

`verify_all.py` re-runs the load-bearing subset of these and asserts the printed values;
it exits non-zero if any number moves.

---

## 7. Integrity

`CHECKSUMS.sha256` lists the SHA-256 of every file in the package. Verify with:

```bash
sha256sum -c CHECKSUMS.sha256          # Linux / macOS / Git Bash
```

```powershell
Get-Content CHECKSUMS.sha256 | ForEach-Object {
  $h,$p = $_ -split '  ',2
  if ((Get-FileHash $p -Algorithm SHA256).Hash -ne $h.ToUpper()) { "FAIL $p" }
}
```

---

## 8. Licence

Three licences apply, by location:

* **data** — everything under `spectrum/`, `u1_charges/`, `operators/`, `catalogue/`
  and `numerics/data/`, together with this documentation — is released under
  **CC BY 4.0**, see `LICENSE-DATA.txt`;
* **code** — everything under `scripts/` and `numerics/code/` — is released under the
  **MIT licence**, see `LICENSE-CODE.txt`;
* **`catalogue/orbifolder_distribution/`** — the redistributed orbifolder model and
  geometry input files — is covered by the **GNU GPL v3**, not by either of the above.
  Its `COPYING`, `AUTHORS` and `NOTICE.md` travel with it. The orbifolder *program* is
  not redistributed here.

If you use this deposit, please cite the paper and the orbifolder paper
([arXiv:1110.5229](https://arxiv.org/abs/1110.5229)).
