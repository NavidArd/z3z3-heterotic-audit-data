"""
[ref] v2 acceptance -- single-command driver (contract v2, W4).

Runs, in order:
    1. battery_points.py            regenerate the 203 admissible configurations (seed 20260803)
    2. eval_A_v2.py                 evaluate them with Implementation A under contract v2
    3. eval_B_v2.py                 evaluate them with Implementation B under contract v2
    4. c8_metric_compare_v2.py      C-8 at the three sealed points, v2 exports
    5. c8_battery_extension_v2.py   C-8 over 78 stratified battery points
    6. battery_compare_v2.py        the twin comparison and its verdict
    7. c9_battery_probe.py          C-9b (c_a != 0) at battery scale -- MF-1 + AMB-9
    8. amb9_eta_probe.py            AMB-9 structural / invariant / historical / magnitude
    9. c11_direction_probe.py       [C11] / B-v2-AMB-1 adjudication
   10. mf4_degeneracy_v2.py         MF-4 degeneracy re-measured under W4
   11. c3_covariance.py             the omega-covariance identity (input-independent, re-run)

Writes the full transcript to `gate4_v2_transcript.txt`.  Every step runs in its own process:
the two implementations define colliding module names (`potential`, `theta`).

BLAS threads pinned to 1 [ref] 4).  Seed 20260803; no other randomness.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = ["battery_points.py", "eval_A_v2.py", "eval_B_v2.py",
         "c8_metric_compare_v2.py", "c8_battery_extension_v2.py", "battery_compare_v2.py",
         "c9_battery_probe.py", "amb9_eta_probe.py", "c11_direction_probe.py",
         "mf4_degeneracy_v2.py", "c3_covariance.py"]


def main():
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[v] = "1"
    chunks = []
    for s in STEPS:
        head = "\n\n" + "#" * 88 + "\n#  %s\n" % s + "#" * 88 + "\n"
        print(head)
        r = subprocess.run([sys.executable, os.path.join(HERE, s)],
                           capture_output=True, text=True, cwd=HERE, env=env)
        print(r.stdout)
        if r.returncode != 0:
            print(r.stderr)
        chunks.append(head + r.stdout + (("\nSTDERR:\n" + r.stderr) if r.returncode else ""))
    with open(os.path.join(HERE, "gate4_v2_transcript.txt"), "w", encoding="utf-8") as f:
        f.write("".join(chunks))
    print("\nwrote gate4_v2_transcript.txt")


if __name__ == "__main__":
    main()
