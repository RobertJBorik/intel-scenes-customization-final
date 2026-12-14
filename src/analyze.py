"""python -m src.analyze [--data-root PATH]"""
import argparse, json, os, time
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import datasets
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, classification_report
from src.models import ScenesCNN, TransferNet, CustomNet
from src.run import find_dirs

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
BEST = "mnv3s_finetune"
CURVE_RUNS = ["baseline_cnn", "augmented_cnn", "mnv3s_frozen", "mnv3s_finetune", "customnet_v1"]

def curves():
    names = [n for n in CURVE_RUNS if os.path.exists(f"artifacts/logs/{n}_history.json")]
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    for a, (k, t) in zip(ax.ravel(), [("loss", "Loss"), ("top1", "Top-1"), ("top5", "Top-5"), ("f1", "Macro-F1")]):
        for n in names:
            h = json.load(open(f"artifacts/logs/{n}_history.json")); ep = [r["epoch"] for r in h]
            l, = a.plot(ep, [r[f"train_{k}"] for r in h], "--", alpha=.6)
            a.plot(ep, [r[f"val_{k}"] for r in h], color=l.get_color(), label=n)
        a.set_title(t); a.set_xlabel("epoch"); a.grid(alpha=.3)
    ax[0, 0].legend(fontsize=8); plt.tight_layout()
    plt.savefig("artifacts/plots/curves_main.png", dpi=150); plt.close()

def confusion(y, p):
    ConfusionMatrixDisplay.from_predictions(y, p, display_labels=CLASSES, xticks_rotation=45, cmap="Blues")
    plt.title(f"{BEST}: test confusion matrix"); plt.tight_layout()
    plt.savefig(f"artifacts/plots/cm_{BEST}.png", dpi=150); plt.close()
    cm = confusion_matrix(y, p)
    off = sorted(((cm[i, j], i, j) for i in range(6) for j in range(6) if i != j), reverse=True)
    txt = "Top confusions (count, true -> predicted):\n"
    txt += "\n".join(f"  {c:3d}  {CLASSES[i]} -> {CLASSES[j]}" for c, i, j in off[:5])
    txt += "\n\n" + classification_report(y, p, target_names=CLASSES, digits=3)
    open("artifacts/confusion_report.txt", "w").write(txt); print(txt)
    return off

def errors(y, p, test_dir, pair, fname, seed=0):
    ds = datasets.ImageFolder(test_dir); assert len(ds) == len(y)
    wrong = np.array([i for i in np.where(y != p)[0] if pair is None or (y[i], p[i]) == pair])
    pick = np.random.default_rng(seed).choice(wrong, size=min(12, len(wrong)), replace=False)
    fig, axs = plt.subplots(3, 4, figsize=(14, 10))
    for a in axs.ravel(): a.axis("off")
    for a, i in zip(axs.ravel(), pick):
        a.imshow(Image.open(ds.samples[i][0]).convert("RGB"))
        a.set_title(f"true: {CLASSES[y[i]]}\npred: {CLASSES[p[i]]}", fontsize=10)
    plt.tight_layout(); plt.savefig(fname, dpi=130); plt.close()

@torch.inference_mode()
def latency(model, device, warmup=20, iters=100):
    model = model.to(device).eval(); x = torch.randn(1, 3, 224, 224, device=device)
    for _ in range(warmup): model(x)
    if device.type == "cuda": torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters): model(x)
    if device.type == "cuda": torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1000

def benchmark():
    cands = {"baseline_cnn": lambda: ScenesCNN("relu"), "customnet_v1": lambda: CustomNet("hardswish"),
             "mnv3s_finetune": lambda: TransferNet("mobilenet_v3_small", freeze=False)}
    acc = pd.read_csv("artifacts/results.csv").drop_duplicates("name", keep="last").set_index("name")
    rows = []
    for n, f in cands.items():
        m = f()
        row = dict(name=n, total_params=sum(q.numel() for q in m.parameters()),
                   size_mb=round(sum(v.numel() * v.element_size() for v in m.state_dict().values()) / 1e6, 2),
                   cpu_ms=round(latency(m, torch.device("cpu")), 1))
        if torch.cuda.is_available(): row["gpu_ms"] = round(latency(m, torch.device("cuda")), 2)
        row["test_top1"], row["test_f1"] = acc.loc[n, "test_top1"], acc.loc[n, "test_f1"]
        rows.append(row)
    df = pd.DataFrame(rows); df.to_csv("artifacts/benchmark.csv", index=False)
    print(df.round(4).to_string(index=False))

def export():
    ck = f"checkpoints/{BEST}.pt"
    if not os.path.exists(ck): raise SystemExit(f"{ck} missing: run  python -m src.run --exp {BEST}")
    m = TransferNet("mobilenet_v3_small", freeze=False)
    m.load_state_dict(torch.load(ck, map_location="cpu")); m.eval()
    ex = torch.randn(1, 3, 224, 224); out = f"artifacts/export/{BEST}.torchscript"
    torch.jit.trace(m, ex).save(out)
    with torch.inference_mode():
        diff = (m(ex) - torch.jit.load(out)(ex)).abs().max().item()
    print(f"export: max abs diff vs eager = {diff:.2e}; size = {os.path.getsize(out) / 1e6:.1f} MB")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data-root", default=None); a = ap.parse_args()
    os.makedirs("artifacts/plots", exist_ok=True); os.makedirs("artifacts/export", exist_ok=True)
    _, test_dir = find_dirs(a.data_root)
    curves()
    d = np.load(f"artifacts/logs/{BEST}_test_preds.npz"); y, p = d["labels"], d["preds"]
    off = confusion(y, p)
    errors(y, p, test_dir, None, "artifacts/plots/errors.png")
    errors(y, p, test_dir, (off[0][1], off[0][2]), "artifacts/plots/errors_top_pair.png")
    benchmark(); export()

if __name__ == "__main__":
    main()
