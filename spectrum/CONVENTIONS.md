# Spectrum conventions

The two conventions below are load-bearing for every count in the paper and in this
package. They are the conventions printed in the manuscript (Sec. 2.4 and App. C);
they are restated here so that the deposit is self-contained.

## 1. The chirality basis: which half of the CPT-doubled listing is kept

The constructor's per-sector listing for this model contains **516 entries: 258
left-chiral multiplets and their 258 CPT conjugates.** The criterion by which the
halves of each pair are told apart is mechanical:

> the tool tags every state with a chirality suffix, the left-chiral member of a pair
> filed under `T(k,l)` appearing with its conjugate under `T(-k,-l)`, and the
> left-chiral tag is the one retained throughout.

The basis is *verified against an invariant before any count is performed*, not adopted
by inspection:

* summing the anomalous charge over the **258 left-chiral multiplets reproduces
  `Tr Q_anom = 480` exactly** — the value the constructor prints in its own banner,
  independently of any spectrum listing;
* summing over the full 516-entry listing gives `0`, as it must, the listing being
  CPT-symmetric.

Only the left-chiral count reproduces the invariant.

Reproduce with: `python scripts/mssm61_parse.py` (parses
`spectrum/mssm61_raw_block.txt`) and `python scripts/anomaly_matrix.py`.

## 2. Trace conventions, stated once

Three inequivalent traces can be written over this spectrum and they do not agree, so
the convention has to be fixed before any anomaly statement is made.

| trace | value |
|---|---|
| over the 258 left-chiral multiplets, each weighted by the dimension of its non-Abelian representation | `Tr Q_m = (480, 0, 0, 0, 0, 0, 0, 0)` |
| over the same 258 multiplets weighted one apiece (dimension-blind) | `(200, -4, -17, -96, 5, 50, 3, -12)` |
| over the CPT-doubled 516-entry listing | identically zero in every component, for any `m` — and therefore useless as an anomaly probe |

**Only the first reproduces the tool's own printed invariant, and it is the convention
used everywhere.** Generator 1 is the anomalous direction.

Because the Gram matrix `t_m . t_n` is exactly diagonal and only `Q_1` is anomalous, an
embedding `Y = sum_m beta_m q^m` is Green-Schwarz orthogonal if and only if `beta_1 = 0`.

Reproduce with: `python scripts/cubic_anomaly_tensor.py` (the full 120-component
`Tr(Q_m Q_n Q_p)` tensor and the six-type mixed anomaly matrix).

## 3. Which selection rules the enumeration actually applied

The paper is explicit that its trilinear census was produced under **the subset of rules
the constructor implemented on this geometry**, not under a complete rule set, and this
is now checkable directly from deposited data rather than taken on trust.

The geometry file
`catalogue/orbifolder_distribution/Geometry/Geometry_Z3xZ3_1_1.txt` declares its
discrete symmetries in one block:

```
$ sed -n '/begin discrete symmetries/,/end discrete symmetries/p' \
      catalogue/orbifolder_distribution/Geometry/Geometry_Z3xZ3_1_1.txt | grep symmetry
new non-R symmetry
new non-R symmetry
new non-R symmetry
new non-R symmetry
new non-R symmetry
```

**Five non-R symmetries and zero R symmetries.** The constructor's coupling routine does
loop over declared R symmetries, so the H-momentum / discrete-R rule is present in the
code — but on this geometry it has no data to act on and is inert. There is therefore no
per-state H-momentum or R-charge column to deposit: the quantity does not exist in this
run.

The consequence is the one the paper states and uses: the census is **over-inclusive**.
An over-count cannot manufacture an absence, so every *absence* claim is safe, while
every rank read off the census is an **upper bound**. The four `eps_abc`-vanishing
terms are carried in `operators/sp3_vf_terms.json` rather than deleted, precisely so
that the selection-rule count and the amplitude count remain separately auditable.

## 4. Slot-balanced is not vectorlike

Each hidden factor has 13 fundamental and 13 antifundamental *slots* in the weighted
counting, so both are **slot-balanced per factor**. The spectrum is nevertheless **not
vectorlike under the product group** `SU(4)_hid x SU(3)_hid`: the multiplet `F_1` sits in
`(4, 3bar)` with no `(4bar, 3)` anywhere in the spectrum, so it is chiral under the
product while contributing balanced slot counts to each factor read separately. Reading
"slot-balanced" as "vectorlike" would erase the configuration the decoupling obstruction
turns on.

Reproduce with: `python scripts/one_leg_check.py`, `python scripts/sextet_legs.py`.
