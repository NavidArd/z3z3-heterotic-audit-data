# Redistributed orbifolder input files — attribution and licence

The four files in this directory are **not the work of the author of the accompanying
paper**. They are redistributed verbatim, unmodified, from the **orbifolder 1.2.1**
distribution.

| file | what it is |
|---|---|
| `Z3xZ3_1_1-1WL-77PatricksModels.txt` | the published `Z3 x Z3` one-Wilson-line MSSM catalogue — the 77 models, each given by its label, geometry reference, `E8 x E8` lattice, two shift vectors and Wilson lines. This is the input file every run in `catalogue/orbifolder_output/` was driven against |
| `Geometry/Geometry_Z3xZ3_1_1.txt` | the space-group and geometry data for `T^6/(Z3 x Z3)`: point group, twist vectors, space-group generators, lattice, fixed-point data, and the discrete-symmetry declarations |
| `COPYING` | the GNU General Public License, version 3 |
| `AUTHORS` | the orbifolder authors, as shipped |

## Authorship

> H. P. Nilles, S. Ramos-Sánchez, P. K. S. Vaudrevange, A. Wingerter,
> *The orbifolder: a tool to study the low energy effective theory of heterotic
> orbifolds*, Comput. Phys. Commun. **183** (2012) 1363,
> [arXiv:1110.5229](https://arxiv.org/abs/1110.5229).

The model catalogue itself is the published `Z3 x Z3` MSSM-like list distributed with
that tool.

## Licence

**These files are covered by the GNU GPL v3** (`COPYING` in this directory), not by the
CC BY 4.0 / MIT licences that cover the rest of this package. See `LICENSE-DATA.txt` and
`LICENSE-CODE.txt` at the package root, both of which exclude this directory explicitly.

Redistribution here is permitted by the GPL: the files are unmodified, the licence text
travels with them, and authorship is stated above. The orbifolder **program** is not
redistributed — only these input files. Build the program from the upstream distribution
as described in the package `README.md` §1.

## Why they are here

Referee comments on the manuscript asked for the model input and the space-group
conventions in a form sufficient to identify the constructing elements and the
fixed-point labels used by the analysis. Depositing these two files closes that request
completely: with them, the orbifolder binary, and the command files deposited beside
every raw output in `catalogue/orbifolder_output/`, every run recorded in this package
can be reproduced from scratch.

## Integrity

These four files are covered by the package's `CHECKSUMS.sha256`, so their bit-identity
to the upstream distribution can be checked by anyone who has it.
