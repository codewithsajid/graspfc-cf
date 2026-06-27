"""Audit one or more predictors on a benchmark directory.

    # smoke sample, built-in references
    python audit/run_audit.py --bench data/sample

    # the full set, your model wrapped in audit/example_predictor.py
    python audit/run_audit.py --bench data/cf --scenes-dir data/graspnet_scenes \
        --predictor audit.example_predictor:load --split novel --out runs/mymodel.json

The references print first so the numbers have an anchor: scene-blind sits at
chance, the clearance read separates the variants.
"""

import argparse
import importlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graspfc_cf import (CFBenchmark, ClearanceReadout, SceneBlindBaseline,
                        audit, format_report)


def _load_predictor(spec):
    """spec is 'module.path:factory'; factory() returns a Predictor."""
    mod_name, _, fn_name = spec.partition(":")
    mod = importlib.import_module(mod_name)
    return getattr(mod, fn_name or "load")()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, help="benchmark dir (pairs.json, ...)")
    ap.add_argument("--scenes-dir", default=None,
                    help="GraspNet-1B scene dir for the full set; omit for the sample")
    ap.add_argument("--split", default=None)
    ap.add_argument("--predictor", default=None,
                    help="'module:factory' for your model; default runs the references")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=None, help="write the report JSON here")
    args = ap.parse_args()

    bench = CFBenchmark.load(args.bench, scenes_dir=args.scenes_dir)
    print(f"loaded {len(bench.pairs)} pairs, {len(bench.groups)} graded groups "
          f"(families: {', '.join(bench.families)})\n")

    if args.predictor:
        models = [(args.predictor, _load_predictor(args.predictor))]
    else:
        models = [("scene-blind (reference)", SceneBlindBaseline()),
                  ("clearance readout (reference)", ClearanceReadout())]

    reports = {}
    for name, model in models:
        rep = audit(model, bench, split=args.split, n_boot=args.n_boot)
        reports[name] = rep
        print(format_report(rep, name), "\n")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(reports, f, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
