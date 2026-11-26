"""Task 4: export to ONNX, check numerical agreement, run with ONNX Runtime.

Models: the Lab 7 baseline and the distilled student (the deployment candidate).
Export: torch.onnx.export, opset 17, dynamic batch axis. onnx.checker validates
the graph. Agreement: logits of PyTorch vs ONNX Runtime (CPUExecutionProvider)
on all 10,000 test images; required max |diff| < 1e-4. Latency: median of 200
(batch 1) / 100 (batch 64) runs after 20 warm-ups, same thread count as PyTorch.
"""
import json
import statistics
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch

from qcommon import RESULTS, get_data, latency_ms, load_model


def ort_latency(sess, batch, runs):
    x = np.random.randn(batch, 1, 28, 28).astype(np.float32)
    for _ in range(20):
        sess.run(None, {"input": x})
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {"input": x})
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1000


def main():
    _, _, test = get_data()
    xt, yt = test.tensors
    out = {"onnx_version": onnx.__version__, "onnxruntime_version": ort.__version__, "opset": 17,
           "torch_threads": torch.get_num_threads()}
    for name in ["baseline", "student_kd"]:
        model = load_model(name)
        path = RESULTS / f"{name}.onnx"
        torch.onnx.export(model, torch.randn(1, 1, 28, 28), str(path), opset_version=17,
                          input_names=["input"], output_names=["logits"],
                          dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
        onnx.checker.check_model(onnx.load(str(path)))
        so = ort.SessionOptions()
        so.intra_op_num_threads = torch.get_num_threads()
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        with torch.no_grad():
            ref = model(xt).numpy()
        got = np.concatenate([sess.run(None, {"input": xt[i:i + 1000].numpy()})[0] for i in range(0, len(xt), 1000)])
        diff = np.abs(ref - got)
        out[name] = {
            "onnx_file_bytes": path.stat().st_size,
            "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
            "within_1e-4": bool(diff.max() < 1e-4),
            "argmax_agreement": float((ref.argmax(1) == got.argmax(1)).mean()),
            "test_acc_pytorch": float((ref.argmax(1) == yt.numpy()).mean()),
            "test_acc_onnxruntime": float((got.argmax(1) == yt.numpy()).mean()),
            "latency_b1_ms_pytorch": latency_ms(model, 1), "latency_b1_ms_onnxruntime": ort_latency(sess, 1, 200),
            "latency_b64_ms_pytorch": latency_ms(model, 64, runs=100),
            "latency_b64_ms_onnxruntime": ort_latency(sess, 64, 100),
        }
        print(name, out[name], flush=True)
    (RESULTS / "onnx_validation.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
