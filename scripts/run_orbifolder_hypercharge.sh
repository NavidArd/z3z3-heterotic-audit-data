#!/bin/bash
# run_orbifolder_hypercharge.sh
#
# Hypercharge re-extraction [ref], ROUTE 1:
# drive the C++ Orbifolder 1.2.1 (Docker image `orbifolder:latest`, binary
# /orbifolder/src/orbifolder/orbifolder, model file
# /orbifolder/Z3xZ3_1_1-1WL-77PatricksModels.txt) on every model of the
# 77-model catalogue and capture, per model:
#
#   * `print gauge group`   -- the TestConfig1 gauge group banner
#   * `print U1 generators` -- the eight 16-component U(1) generators t_m
#   * `print simple roots`  -- the simple roots of the non-abelian factors
#   * `print anomaly info`  -- tr Q_m, tr Q_m^3, tr Q_m Q_n^2
#   * `analyze config print SU(5) simple roots`  (run INSIDE the vev-config
#     directory -- this is the proven command pattern, see
#     u1_charges/orbifolder_confirm/cmd_su5roots.txt) -- the tool's OWN
#     hypercharge generator, the four SU(5) origin roots, and the resulting
#     SMConfig spectrum with per-state hypercharges.
#
# The gauge-group prints are ordered BEFORE `analyze config` on purpose: the
# analysis installs and selects a new vev-configuration ("SMConfig1") and
# would change the U(1) basis under the printed generators.
#
# Driver pattern copied from scripts/run_orbifolder_three_models.sh
# (proven). Incremental: a model is SKIPPED if out_hyper.txt already exists and
# is non-empty [ref] 8.1: never re-run completed models).
#
# Usage:  bash scripts/run_orbifolder_hypercharge.sh [MODEL...]
#         (no arguments = all 77 models)
set -u
BASE="the reproduction package/catalogue/orbifolder_output"

if [ "$#" -gt 0 ]; then
  MODELS="$*"
else
  MODELS="$(for i in $(seq 0 75); do echo MSSM$i; done) MSSM1076"
fi

for M in $MODELS; do
  DIR="$BASE/$M"
  mkdir -p "$DIR"
  OUT="$DIR/out_hyper.txt"
  CMD="$DIR/cmd_hyper.txt"
  cat > "$CMD" <<EOF
cd $M
cd gauge group
print gauge group
print U1 generators
print simple roots
print anomaly info
cd..
cd vev-config
analyze config print SU(5) simple roots
cd..
exit
yes
EOF
  if [ -s "$OUT" ]; then echo "SKIP $M (exists, $(wc -c < "$OUT") bytes)"; continue; fi
  WDIR="$(cygpath -w "$DIR")"
  echo "RUN  $M..."
  MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*" docker run --rm -i -v "${WDIR}:/io" orbifolder bash -c \
    "/orbifolder/src/orbifolder/orbifolder /orbifolder/Z3xZ3_1_1-1WL-77PatricksModels.txt < /io/cmd_hyper.txt > /io/out_hyper.txt 2>&1"
  echo "DONE $M -> $OUT ($(wc -c < "$OUT") bytes)"
done
echo "ALL RUNS COMPLETE"
