"""Quality gate: stop a weak model from being published.

Reads metrics.json, prints a report, and exits with an error if the model
misses too many cases of any class.

Usage:
    python ml/check_model.py models/metrics.json --min-recall 0.7
"""
import argparse
import json
from pathlib import Path

NAMES = {
    "cocci": "Coccidiosis",
    "healthy": "Healthy",
    "ncd": "Newcastle disease",
    "salmo": "Salmonella",
}


def report(metrics, min_recall):
    """Return (markdown report, list of classes that failed)."""
    classes, matrix = metrics["classes"], metrics["confusion_matrix"]
    healthy = classes.index("healthy")
    failed = [name for name in classes if metrics["recall"][name] < min_recall]
    lines = [
        "## Model report",
        "",
        f"Tested on {metrics['test_images']} photos the model had not seen. "
        f"Overall accuracy: {metrics['accuracy']:.0%}.",
        "",
        "| Class | Test photos | Caught | Wrongly called healthy | Result |",
        "|---|---|---|---|---|",
    ]
    for i, name in enumerate(classes):
        missed = "-" if i == healthy else str(matrix[i][healthy])
        result = "Below target" if name in failed else "Pass"
        lines.append(f"| {NAMES[name]} | {sum(matrix[i])} | {metrics['recall'][name]:.0%} "
                     f"| {missed} | {result} |")
    lines += [
        "",
        f"Target: catch at least {min_recall:.0%} of every class.",
        "",
        "The test photos come from the same Tanzanian farms as the training photos. "
        "Expect lower results on other farms. This is not a diagnosis tool.",
    ]
    return "\n".join(lines), failed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics")
    parser.add_argument("--min-recall", type=float, default=0.7)
    parser.add_argument("--save", help="also write the report to this file")
    args = parser.parse_args()

    text, failed = report(json.loads(Path(args.metrics).read_text()), args.min_recall)
    print(text)
    if args.save:
        Path(args.save).write_text(text + "\n", encoding="utf-8")
    if failed:
        raise SystemExit(f"\nNot good enough to publish. Below target: {', '.join(failed)}")


if __name__ == "__main__":
    main()
