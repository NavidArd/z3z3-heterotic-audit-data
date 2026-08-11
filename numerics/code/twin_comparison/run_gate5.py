"""
[ref] -- Hessian cross-comparison: single-command driver.

Runs, in order:
    1. gate5_hess_dump.py A     Implementation A's analytic Hessian over the comparison set
    2. gate5_hess_dump.py B     Implementation B's, in its own process
    3. gate5_hess_compare.py    the twin comparison and its verdict
    4. gate5_d8_probe.py        the D8 sub-gate failures found by the comparison set

Writes the transcript to `gate5_transcript.txt`.  Each step runs in its own process: the two
implementations define colliding module names (`potential`, `theta`, `hessian`).

Comparison set: 3 sealed points + 61 stratified [ref] battery points (seed 20260803).
BLAS threads pinned to 1 [ref] 4).  ~2 min.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = [("gate5_hess_dump.py", "A"), ("gate5_hess_dump.py", "B"),
         ("gate5_hess_compare.py", None), ("gate5_d8_probe.py", None)]


def main():
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[v] = "1"
    chunks = []
    for script, arg in STEPS:
        label = script + ((" " + arg) if arg else "")
        head = "\n\n" + "#" * 88 + "\n#  %s\n" % label + "#" * 88 + "\n"
        print(head)
        cmd = [sys.executable, os.path.join(HERE, script)] + ([arg] if arg else [])
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE, env=env)
        print(r.stdout)
        if r.returncode != 0:
            print(r.stderr)
        chunks.append(head + r.stdout + (("\nSTDERR:\n" + r.stderr) if r.returncode else ""))
    with open(os.path.join(HERE, "gate5_transcript.txt"), "w", encoding="utf-8") as f:
        f.write("".join(chunks))
    print("\nwrote gate5_transcript.txt")


if __name__ == "__main__":
    main()
