"""Task 4 robustness check: plain vs distilled student over several seeds.

One seed (42, distill.py) is not enough to tell a ~0.4-point difference from
noise, so both students are trained again with seeds 1, 2, 3 (seed controls
initial weights and data order; same seed -> same init and order for both).
Same setup as distill.py: 10 epochs, Adam 1e-3, batch 128, T=4, alpha=0.5.
"""
import csv
import json
import statistics

from common import RESULTS, StudentCNN, evaluate, get_data, load_model, set_seeds, train_epochs
from distill import EPOCHS, kd_loss_fn

SEEDS = [1, 2, 3]


def main():
    _, _, test = get_data()
    teacher = load_model("baseline").eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    base = json.loads((RESULTS / "distillation.json").read_text())
    rows = [{"seed": 42, "student_plain": base["student_plain"]["test_acc"], "student_kd": base["student_kd"]["test_acc"]}]
    for seed in SEEDS:
        row = {"seed": seed}
        for name, loss in [("student_plain", None), ("student_kd", kd_loss_fn(teacher))]:
            set_seeds(seed)
            s = StudentCNN()
            train_epochs(s, EPOCHS, loss_fn=loss, seed=seed)
            row[name] = evaluate(s, test)
        rows.append(row)
        print(row, flush=True)
    for r in rows:
        r["kd_minus_plain_pp"] = round(100 * (r["student_kd"] - r["student_plain"]), 2)
    with open(RESULTS / "distillation_seeds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {k: {"mean": statistics.mean(r[k] for r in rows), "stdev": statistics.stdev(r[k] for r in rows)}
               for k in ("student_plain", "student_kd", "kd_minus_plain_pp")}
    (RESULTS / "distillation_seeds_summary.json").write_text(json.dumps(summary, indent=1))
    print(summary)


if __name__ == "__main__":
    main()
