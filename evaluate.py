"""Run an offline transit-candidate benchmark from user-supplied CSV files."""

import argparse
import json
from pathlib import Path

from exo_data import load_curves, split_curves
from exo_metrics import select_threshold, summarize
from exo_models import candidate_models


def run(train_path, test_path=None, seed=42):
    train = load_curves(train_path)
    external = load_curves(test_path) if test_path is not None else None
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = split_curves(train, external, seed)
    results = {}
    for name, model in candidate_models(seed).items():
        model.fit(x_train, y_train)
        validation_scores = model.predict_proba(x_val)[:, 1]
        threshold = select_threshold(y_val, validation_scores)
        results[name] = {
            "validation": summarize(y_val, validation_scores, threshold),
            "test": summarize(y_test, model.predict_proba(x_test)[:, 1], threshold),
        }
    selected = max(results, key=lambda name: results[name]["validation"]["average_precision"])
    return {
        "seed": seed, "test_source": "external" if external is not None else "internal",
        "sizes": {"train": len(y_train), "validation": len(y_val), "test": len(y_test)},
        "selected_by_validation_ap": selected, "models": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(run(args.train, args.test, args.seed), indent=2, allow_nan=False)
    if args.output is not None:
        args.output.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
