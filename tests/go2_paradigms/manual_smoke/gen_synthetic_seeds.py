"""Generate synthetic multi-seed eval fixtures for Package D (PLAN.md Phase 4.2/4.3).

NOT real training data. Only 1 real seed exists per arm so far (A0/A1/B0's
`in_distribution` eval JSONs in `/tmp/go2_paradigms_eval/`) -- nowhere near the 5
seeds spec §13's statistics need. This script takes each real seed-0 file as a
baseline and perturbs every metric with a small amount of noise to fabricate 4 more
"seeds", clearly labeled as synthetic, so `analysis/aggregate.py` and
`analysis/report.py` can be exercised end to end against a realistic multi-seed shape
before real 5-seed training runs exist. The synthetic files are written under
`/tmp/go2_paradigms_eval_synthetic/` -- a different directory from the real
single-seed files, so the two are never confused on disk.

Perturbation: +/- 5% relative Gaussian noise per scalar metric (seed-0 itself is left
byte-identical to the real file, seeds 1-4 are perturbed), NaN training-history
metrics (env_steps_to_80pct / wall_clock_hours / gpu_hours -- not yet backfilled even
in the real files) are left as NaN in every synthetic seed too, since fabricating
those specifically would misrepresent training cost, which is exactly what spec §13
is most insistent about not faking.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

REAL_DIR = Path("/tmp/go2_paradigms_eval")
SYNTH_DIR = Path("/tmp/go2_paradigms_eval_synthetic")
ARMS = ["a0", "a1", "b0"]
SUITE = "in_distribution"
NUM_SEEDS = 5
NOISE_REL_STD = 0.05


def perturb(value: object, rng: np.random.Generator) -> object:
    if isinstance(value, list):
        return [perturb(v, rng) for v in value]
    if isinstance(value, float) and np.isnan(value):
        return value  # never fabricate training-history metrics
    if isinstance(value, (int, float)):
        noise = 1.0 + rng.normal(0.0, NOISE_REL_STD)
        return float(value) * noise
    return value


def main() -> None:
    SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        real_path = REAL_DIR / f"{arm}_{SUITE}.json"
        record = json.loads(real_path.read_text())
        for seed in range(NUM_SEEDS):
            if seed == 0:
                seed_record = copy.deepcopy(record)
            else:
                rng = np.random.default_rng(hash((arm, seed)) % (2**32))
                seed_record = {k: perturb(v, rng) for k, v in record.items()}
                # param_count must stay an int and identical across seeds -- same
                # architecture, not something noise should touch.
                seed_record["param_count"] = record["param_count"]
            out_path = SYNTH_DIR / f"{arm}_{SUITE}_seed{seed}.SYNTHETIC.json"
            out_path.write_text(json.dumps(seed_record, indent=2))
            print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
