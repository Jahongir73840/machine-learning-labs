"""Task 5: one table organised by the Ch. 9 efficiency pillars (data, model, compute, energy).

Energy: inference energy is measured with CodeCarbon (OfflineEmissionsTracker) around
2,000 batch-64 forward passes (128k images) per model. On this Windows laptop
CodeCarbon has no access to RAPL / Intel Power Gadget, so it estimates CPU power
from the processor's TDP; the energy figure is then proportional to run time and
is only an estimate. The method CodeCarbon used is recorded.
"""
import csv
import json
import logging
import time

import torch

from common import RESULTS, evaluate, flops_per_sample, get_data, load_model, n_nonzero, n_params

VARIANTS = [
    ("baseline", "Baseline CNN (dense)"),
    ("pruned_global_90", "Unstructured global 90% + FT"),
    ("structured_50", "Structured 50% filters + FT"),
    ("student_plain", "Student, labels only"),
    ("student_kd", "Student, distilled (T=4, a=0.5)"),
]
N_BATCHES, BATCH = 2000, 64


def energy_joules(model):
    x = torch.randn(BATCH, 1, 28, 28)
    try:
        from codecarbon import OfflineEmissionsTracker
        logging.getLogger("codecarbon").setLevel(logging.ERROR)
        tracker = OfflineEmissionsTracker(country_iso_code="POL", measure_power_secs=1, save_to_file=False,
                                          log_level="error")
        with torch.no_grad():
            for _ in range(20):
                model(x)
            tracker.start()
            t0 = time.perf_counter()
            for _ in range(N_BATCHES):
                model(x)
            secs = time.perf_counter() - t0
            tracker.stop()
        d = tracker.final_emissions_data  # energy in kWh, power in W
        method = f"codecarbon {d.cpu_model}, cpu_power={d.cpu_power:.1f} W, ram_power={d.ram_power:.1f} W"
        return d.energy_consumed * 3.6e6, d.cpu_energy * 3.6e6, secs, method
    except Exception as e:  # noqa: BLE001
        return None, None, None, f"codecarbon failed: {e}"


def main():
    train, _, test = get_data()
    base_info = json.loads((RESULTS / "baseline.json").read_text())
    kd = json.loads((RESULTS / "distillation.json").read_text())
    lat = {r["model"]: r for r in csv.DictReader(open(RESULTS / "latency_size.csv"))}
    epochs = {"baseline": base_info["epochs"], "pruned_global_90": base_info["epochs"] + 3,
              "structured_50": base_info["epochs"] + 3, "student_plain": kd["epochs"], "student_kd": kd["epochs"]}
    rows = []
    for name, label in VARIANTS:
        m = load_model(name)
        if name in lat:
            l1, l64, size, sparse_size = (float(lat[name]["latency_b1_ms"]), float(lat[name]["latency_b64_ms"]),
                                          int(lat[name]["size_dense_bytes"]), int(lat[name]["size_sparse_csr_int32_bytes"]))
        else:
            l1, l64, size = kd[name]["latency_ms_b1"], kd[name]["latency_ms_b64"], kd[name]["size_bytes"]
            sparse_size = size
        j, cpu_j, secs, method = energy_joules(m)
        n_img = N_BATCHES * BATCH
        rows.append({
            "variant": label,
            # data pillar
            "train_images_seen": epochs[name] * len(train),
            "supervision": "labels + teacher soft targets" if name == "student_kd" else "labels",
            # model pillar
            "params": n_params(m), "nonzero_params": n_nonzero(m),
            "size_dense_kb": round(size / 1024, 1), "size_best_format_kb": round(min(size, sparse_size) / 1024, 1),
            "test_acc": round(evaluate(m, test), 4),
            # compute pillar
            "flops_executed_dense": flops_per_sample(m), "flops_nonzero": flops_per_sample(m, count_nonzero=True),
            "latency_b1_ms": round(l1, 4), "latency_b64_ms": round(l64, 3),
            # energy pillar
            "energy_mJ_per_image": round(1000 * j / n_img, 4) if j else None,
            "cpu_energy_mJ_per_image": round(1000 * cpu_j / n_img, 4) if cpu_j else None,
            "energy_run_s": round(secs, 2) if secs else None, "energy_method": method,
        })
        print(rows[-1], flush=True)
    with open(RESULTS / "efficiency_pillars.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
