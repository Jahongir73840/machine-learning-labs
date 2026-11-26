"""Task 1: oversized baseline CNN (~1M parameters), 10 epochs Adam 1e-3, batch 128."""
import json

from common import (RESULTS, BigCNN, evaluate, flops_per_sample, get_data, latency_ms, n_params, save_model,
                    set_seeds, state_dict_bytes, train_epochs)

EPOCHS = 10


def main():
    set_seeds()
    model = BigCNN()
    _, val, test = get_data()
    log = []
    train_epochs(model, EPOCHS, log=log)
    for r in log:
        print(r)
    res = {
        "model": "BigCNN(32, 64, 300)", "epochs": EPOCHS, "params": n_params(model),
        "per_layer_params": {n: p.numel() for n, p in model.named_parameters()},
        "val_acc": evaluate(model, val), "test_acc": evaluate(model, test),
        "size_bytes_state_dict": state_dict_bytes(model),
        "flops_per_sample": flops_per_sample(model),
        "latency_ms_b1": latency_ms(model, 1), "latency_ms_b64": latency_ms(model, 64, runs=100),
        "train_seconds": sum(r["seconds"] for r in log), "train_log": log,
    }
    save_model(model, "baseline", test_acc=res["test_acc"])
    (RESULTS / "baseline.json").write_text(json.dumps(res, indent=1))
    print({k: v for k, v in res.items() if k not in ("train_log", "per_layer_params")})


if __name__ == "__main__":
    main()
