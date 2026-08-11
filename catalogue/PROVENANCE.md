# Provenance of the model input

## The model, in the paper itself

The vacuum studied in the paper is specified completely by its two shift vectors and its
single Wilson line, together with the `Z3 x Z3` space group. **Those data are printed in
the manuscript** (eqs. 13–14). From them the spectrum and the selection rules can be
regenerated with orbifolder 1.2.1 without any file from this deposit.

This directory exists because the *catalogue* statement quantifies over 77 models, not
one, and because a referee should not have to re-run the constructor to check a count.

## The 77-model catalogue file

Every run recorded here was driven against

```
/orbifolder/Z3xZ3_1_1-1WL-77PatricksModels.txt
```

which is **part of the orbifolder 1.2.1 distribution itself** — it sits in the root of
the unpacked source tree, alongside `COPYING` (GNU GPL v3), and is the published
`Z3 x Z3` one-Wilson-line MSSM catalogue of

> H. P. Nilles, S. Ramos-Sánchez, P. K. S. Vaudrevange, A. Wingerter,
> *The orbifolder: a tool to study the low energy effective theory of heterotic
> orbifolds*, [arXiv:1110.5229](https://arxiv.org/abs/1110.5229).

The space-group and geometry data are likewise distribution files
(`Geometry/Geometry_Z3xZ3_1_1.txt`, `All138SpaceGroups.txt`).

### Redistribution

**Both files are redistributed here**, unmodified, in
[`orbifolder_distribution/`](orbifolder_distribution/), together with the orbifolder
`COPYING` (GPL v3) and `AUTHORS`. GPL v3 permits this: the files are unaltered, the
licence text travels with them, and authorship is stated. See
[`orbifolder_distribution/NOTICE.md`](orbifolder_distribution/NOTICE.md).

They are **not** covered by this package's CC BY 4.0 / MIT licences, and both licence
files carve them out explicitly. The orbifolder *program* is not redistributed — build
it from the upstream distribution as the package `README.md` §1 describes.

Alongside them the package deposits the **output** of running the unmodified tool on
those inputs: per model, the command file that was fed to it and the verbatim print-out
it returned (`orbifolder_output/MSSM*/`), plus the full catalogue print-out
(`orbifolder_raw_output.txt.gz`). Every count and every derived embedding can be checked
from that output alone; the model file makes it possible to regenerate the output itself.

## The runs

`scripts/run_orbifolder_hypercharge.sh` is the driver. Per model it writes a command
file and captures the output of, in this order:

```
print gauge group          the TestConfig1 gauge-group banner
print U1 generators        the eight 16-component generators t_m
print simple roots         the simple roots of the non-abelian factors
print anomaly info         tr Q_m, tr Q_m^3, tr Q_m Q_n^2
analyze config print SU(5) simple roots
                           the tool's OWN hypercharge generator, the four SU(5)
                           origin roots, and the resulting Standard-Model
                           configuration spectrum with per-state hypercharges
```

The ordering matters and is not incidental: the gauge-group prints come **before**
`analyze config`, because the analysis installs and selects a new vev-configuration and
would otherwise change the basis the generators are printed in.

Both the command file and the output are deposited for every model, so any single run
can be replayed by hand against a fresh build of the tool and diffed.
