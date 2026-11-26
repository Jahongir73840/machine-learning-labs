"""Task 4: knowledge distillation into a ~100k-parameter student.

Teacher = the oversized baseline (frozen, eval mode). Student = StudentCNN (105,866 params).
Loss = alpha * CE(student, labels) + (1 - alpha) * T^2 * KL(p_teacher^T || p_student^T),
with p^T = softmax(logits / T), T = 4, alpha = 0.5. The KL is computed with
F.kl_div(log_softmax(student/T), softmax(teacher/T), reduction='batchmean'),
i.e. teacher distribution as the target (Hinton et al.); T^2 keeps the soft-target
gradients on the same scale as the CE gradients.
Both students: same seed, same initial weights, same data order, 10 epochs Adam 1e-3.
"""
import json

import torch
import torch.nn.functional as F

from common import (RESULTS, StudentCNN, evaluate, get_data, latency_ms, load_model, n_params, save_model, set_seeds,
                    state_dict_bytes, train_epochs, flops_per_sample)

T, ALPHA, EPOCHS = 4.0, 0.5, 10


def kd_loss_fn(teacher):
    def loss(student_logits, x, y):
        with torch.no_grad():
            t_logits = teacher(x)
        ce = F.cross_entropy(student_logits, y)
        kl = F.kl_div(F.log_softmax(student_logits / T, dim=1), F.softmax(t_logits / T, dim=1),
                      reduction="batchmean")
        return ALPHA * ce + (1 - ALPHA) * T * T * kl
    return loss


def main():
    _, val, test = get_data()
    teacher = load_model("baseline").eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    res = {"teacher_test_acc": evaluate(teacher, test), "T": T, "alpha": ALPHA, "epochs": EPOCHS}
    for name, loss in [("student_plain", None), ("student_kd", kd_loss_fn(teacher))]:
        set_seeds()
        student = StudentCNN()  # identical init for both (same seed)
        log = []
        train_epochs(student, EPOCHS, loss_fn=loss, log=log)
        res[name] = {"params": n_params(student), "val_acc": evaluate(student, val),
                     "test_acc": evaluate(student, test), "size_bytes": state_dict_bytes(student),
                     "flops_per_sample": flops_per_sample(student),
                     "latency_ms_b1": latency_ms(student, 1), "latency_ms_b64": latency_ms(student, 64, runs=100),
                     "train_seconds": sum(r["seconds"] for r in log), "train_log": log}
        save_model(student, name, test_acc=res[name]["test_acc"])
        print(name, {k: v for k, v in res[name].items() if k != "train_log"}, flush=True)
    (RESULTS / "distillation.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
