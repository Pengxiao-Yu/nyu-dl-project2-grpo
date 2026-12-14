"""Summarize the revision from the saved predictions and select a GRPO checkpoint."""
import argparse
import collections
import json
import re
from pathlib import Path

LABELS = {
    "base": "Frozen Qwen",
    "starter_reward": "GRPO, starter reward",
    "exact_reward": "GRPO, exact-only reward",
    "sft": "SFT only",
    "warm_grpo": "SFT + GRPO",
    "warm_grpo_low": "SFT + GRPO, lower LR",
}
ORDER = tuple(LABELS)
SHAPES = {
    "n + n": "Addition",
    "n - n": "Subtraction",
    "n * n": "Multiplication",
    "n + n * n": "Add with multiplication",
    "(n - n) * n": "Parenthesized product",
    "n * n - n": "Product minus term",
}


def read(path):
    return json.loads(path.read_text())


def correct(row):
    return row["prediction"] == int(row["answer"])


def metrics(rows):
    scores = {}
    for key in ("all", "easy", "medium", "hard"):
        group = [r for r in rows if key == "all" or r["difficulty"] == key]
        scores[key] = {
            "n": len(group), "correct": sum(correct(r) for r in group),
            "valid": sum(r["prediction"] != -999999 for r in group),
        }
    return scores


def shape_rows(rows):
    counts = collections.defaultdict(lambda: {"n": 0, "correct": 0})
    for row in rows:
        shape = re.sub(r"[0-9]+", "n", row["expression"])
        counts[SHAPES[shape]]["n"] += 1
        counts[SHAPES[shape]]["correct"] += correct(row)
    return dict(counts)


def run_data(cold, warm, low):
    sft_stats = read(warm / "sft_stats.json")
    grpo_stats = read(warm / "grpo_stats.json")
    low_stats = read(low / "grpo_stats.json")
    metrics_paths = {
        "base": cold / "base_validation.json",
        "starter_reward": cold / "starter_reward" / "validation.json",
        "exact_reward": cold / "exact_reward" / "validation.json",
        "sft": warm / f"sft_epoch_{sft_stats['selected_epoch']}.json",
        "warm_grpo": warm / f"grpo_step_{grpo_stats['selected_step']}.json",
        "warm_grpo_low": low / f"grpo_step_{low_stats['selected_step']}.json",
    }
    cases = {tag: read(path) for tag, path in metrics_paths.items()}
    baselines = [(r["id"], r["expression"], r["answer"], r["difficulty"]) for r in cases["base"]]
    for tag, rows in cases.items():
        assert len(rows) == 300
        assert [(r["id"], r["expression"], r["answer"], r["difficulty"]) for r in rows] == baselines
        assert metrics(rows) == read(metrics_paths[tag].with_suffix(".metrics.json"))
    measured = {tag: metrics(rows) for tag, rows in cases.items()}
    choices = ("starter_reward", "exact_reward", "warm_grpo", "warm_grpo_low")
    selected = max(choices, key=lambda tag: measured[tag]["all"]["correct"])
    advisors = {
        "starter_reward": cold / "starter_reward" / "adapter",
        "exact_reward": cold / "exact_reward" / "adapter",
        "warm_grpo": warm / "grpo_adapter",
        "warm_grpo_low": low / "grpo_adapter",
    }
    history = {
        "starter_reward": read(cold / "starter_reward/history.json"),
        "exact_reward": read(cold / "exact_reward/history.json"),
        "sft": read(warm / "sft_history.json"),
        "warm_grpo": read(warm / "grpo_history.json"),
        "warm_grpo_low": read(low / "grpo_history.json"),
    }
    stats = {
        "starter_reward": read(cold / "starter_reward/stats.json"),
        "exact_reward": read(cold / "exact_reward/stats.json"),
        "sft": sft_stats,
        "warm_grpo": grpo_stats,
        "warm_grpo_low": low_stats,
    }
    epochs = {path.name: read(path) for path in sorted(warm.glob("sft_epoch_*.metrics.json"))}
    checkpoints = sorted(warm.glob("grpo_step_*.metrics.json"),
                         key=lambda path: int(path.name.split("_")[2].split(".")[0]))
    steps = {path.name: read(path) for path in checkpoints}
    return {
        "metrics": measured, "selected": selected,
        "selected_adapter": str(advisors[selected]), "cases": cases,
        "history": history, "stats": stats, "epochs": epochs,
        "steps": steps, "shapes": {tag: shape_rows(rows) for tag, rows in cases.items()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cold", type=Path, default=Path("run"))
    parser.add_argument("--warm", type=Path, default=Path("warm_run"))
    parser.add_argument("--low", type=Path, default=Path("low_lr_run"))
    parser.add_argument("--output", type=Path, default=Path("revision.json"))
    args = parser.parse_args()
    data = run_data(args.cold, args.warm, args.low)
    reduced = {key: value for key, value in data.items() if key not in {"cases", "history"}}
    args.output.write_text(json.dumps(reduced, indent=2) + "\n")
    for tag in ORDER:
        values = data["metrics"][tag]["all"]
        print(f"{LABELS[tag]:22s} {values['correct']}/{values['n']}")
    print("Selected:", data["selected"], data["selected_adapter"])


if __name__ == "__main__":
    main()
