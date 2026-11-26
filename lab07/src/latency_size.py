"""Task 3: latency and on-disk size, dense vs sparse formats.

1. Whole-model latency (dense PyTorch kernels) of baseline, unstructured-pruned
   and structurally pruned models, batch 1 and 64.
2. Layer micro-benchmark: fc1 (3136 -> 300, 94% of the parameters) as a dense
   GEMM vs torch.sparse CSR matmul, at magnitude sparsity 0.5 ... 0.99.
3. On-disk size of each model: dense torch.save, sparse COO, CSR (int64 and
   int32 indices), and gzip of the dense file.
"""
import csv
import gzip
import io

import torch

from common import PRUNABLE, RESULTS, latency_ms, load_model, n_nonzero, n_params
from prune import magnitude_masks

VARIANTS = ["baseline", "pruned_global_90", "pruned_global_95", "structured_25", "structured_50"]


def nbytes(obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.tell()


def sparse_state(model, fmt):
    sd = {}
    for k, v in model.state_dict().items():
        name = k.split(".")[0]
        if k.endswith("weight") and name in PRUNABLE:
            w2 = v.reshape(v.shape[0], -1)
            if fmt == "coo":
                sd[k] = w2.to_sparse()
            else:
                csr = w2.to_sparse_csr()
                if fmt == "csr32":
                    csr = torch.sparse_csr_tensor(csr.crow_indices().int(), csr.col_indices().int(), csr.values(),
                                                  size=csr.shape)
                sd[k] = csr
        else:
            sd[k] = v
    return sd


def time_fn(fn, runs=200, warmup=20):
    import statistics
    import time
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1000


def main():
    torch.manual_seed(0)
    rows = []
    for name in VARIANTS:
        m = load_model(name)
        dense = nbytes(m.state_dict())
        buf = io.BytesIO()
        torch.save(m.state_dict(), buf)
        gz = len(gzip.compress(buf.getvalue(), compresslevel=9))
        rows.append({"model": name, "params_stored": n_params(m), "params_nonzero": n_nonzero(m),
                     "latency_b1_ms": round(latency_ms(m, 1), 4), "latency_b64_ms": round(latency_ms(m, 64, runs=100), 3),
                     "size_dense_bytes": dense, "size_sparse_coo_bytes": nbytes(sparse_state(m, "coo")),
                     "size_sparse_csr_int64_bytes": nbytes(sparse_state(m, "csr")),
                     "size_sparse_csr_int32_bytes": nbytes(sparse_state(m, "csr32")),
                     "size_dense_gzip_bytes": gz})
        print(rows[-1], flush=True)
    with open(RESULTS / "latency_size.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # fc1 micro-benchmark: dense GEMM vs CSR sparse matmul
    base = load_model("baseline")
    W = base.fc1.weight.detach()
    micro = []
    with torch.no_grad():
        for s in [0.0, 0.5, 0.75, 0.9, 0.95, 0.99]:
            if s == 0:
                Ws = W.clone()
            else:
                thr = W.abs().flatten().kthvalue(int(s * W.numel())).values
                Ws = W * (W.abs() > thr)
            csr = Ws.to_sparse_csr()
            for batch in (1, 64):
                x = torch.randn(batch, W.shape[1])
                xt = x.t().contiguous()
                d = time_fn(lambda: x @ Ws.t())
                sp = time_fn(lambda: torch.sparse.mm(csr, xt))
                assert torch.allclose(x @ Ws.t(), torch.sparse.mm(csr, xt).t(), atol=1e-4)
                micro.append({"sparsity": s, "nnz": int(csr.values().numel()), "batch": batch,
                              "dense_gemm_ms": round(d, 4), "csr_spmm_ms": round(sp, 4),
                              "sparse_speedup": round(d / sp, 2)})
                print(micro[-1], flush=True)
    with open(RESULTS / "sparse_kernel_fc1.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(micro[0]))
        w.writeheader()
        w.writerows(micro)


if __name__ == "__main__":
    main()
