"""Script entry point: `python -m evals.run_eval [--live]`. Logic lives in `lodestar.evaluation`."""

from __future__ import annotations

import json
import sys

from lodestar.evaluation import run_e2e_evaluation

if __name__ == "__main__":
    print(json.dumps(run_e2e_evaluation(live="--live" in sys.argv), indent=2))
