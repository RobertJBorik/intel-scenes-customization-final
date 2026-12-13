import os, json, time, csv, numpy as np, torch, torch.nn as nn
from src.components import MacroF1Meter, TopKAccuracy
from src.data import set_seed, build_datasets, make_loaders
from src.models import count_params

def _prep(x, y, device):
    x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
    return x, y.to(device, non_blocking=True)

@torch.no_grad()
def evaluate(model, loader, loss_fn, device, collect=False):
    model.eval()
    f1, tk = MacroF1Meter(6), TopKAccuracy((1, 5))
    tot, n, P, L = 0.0, 0, [], []
    for x, y in loader:
        x, y = _prep(x, y, device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out = model(x)
        out = out.float()
        tot += loss_fn(out, y).item() * y.size(0); n += y.size(0)
        f1.update(out, y); tk.update(out, y)
        if collect: P.append(out.argmax(1).cpu()); L.append(y.cpu())
    a = tk.compute()
    res = dict(loss=tot / n, top1=a[1], top5=a[5], f1=f1.compute())
    if collect: res["preds"], res["labels"] = torch.cat(P).numpy(), torch.cat(L).numpy()
    return res

def run_experiment(name, model_fn, loss_fn, train_dir, test_dir, aug=False, epochs=12,
                   lr=2e-3, wd=5e-4, bs=64, seed=42, num_workers=2, param_groups_fn=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    tr, va, te, classes = build_datasets(train_dir, test_dir, aug=aug, seed=seed)
    tl, vl, tel = make_loaders(tr, va, te, bs=bs, num_workers=num_workers, seed=seed)
    model = model_fn().to(device).to(memory_format=torch.channels_last)
    params = param_groups_fn(model) if param_groups_fn else model.parameters()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    max_lr = [g["lr"] for g in opt.param_groups]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, epochs=epochs,
                                                steps_per_epoch=len(tl), pct_start=0.2)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    os.makedirs("checkpoints", exist_ok=True); os.makedirs("artifacts/logs", exist_ok=True)
    hist, best_f1, best_ep, t0 = [], -1, 0, time.time()
    for ep in range(1, epochs + 1):
        model.train()
        f1, tk = MacroF1Meter(6), TopKAccuracy((1, 5)); tot, n = 0.0, 0
        for x, y in tl:
            x, y = _prep(x, y, device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                out = model(x)
            loss = loss_fn(out.float(), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * y.size(0); n += y.size(0)
            f1.update(out.detach().float(), y); tk.update(out.detach().float(), y)
        a = tk.compute(); v = evaluate(model, vl, loss_fn, device)
        row = dict(epoch=ep, train_loss=tot / n, train_top1=a[1], train_top5=a[5], train_f1=f1.compute(),
                   val_loss=v["loss"], val_top1=v["top1"], val_top5=v["top5"], val_f1=v["f1"])
        hist.append(row)
        print(f"[{name}] ep{ep:02d} train {row['train_loss']:.3f}/{a[1]:.3f} | "
              f"val {v['loss']:.3f}/{v['top1']:.3f} f1 {v['f1']:.3f}")
        if v["f1"] > best_f1:
            best_f1, best_ep = v["f1"], ep
            torch.save(model.state_dict(), f"checkpoints/{name}.pt")
    train_time = time.time() - t0
    model.load_state_dict(torch.load(f"checkpoints/{name}.pt", map_location=device))
    val = evaluate(model, vl, loss_fn, device)
    test = evaluate(model, tel, loss_fn, device, collect=True)
    json.dump(hist, open(f"artifacts/logs/{name}_history.json", "w"), indent=1)
    np.savez(f"artifacts/logs/{name}_test_preds.npz", preds=test["preds"], labels=test["labels"])
    summary = dict(name=name, aug=aug, epochs=epochs, params=count_params(model), best_epoch=best_ep,
                   val_top1=val["top1"], val_f1=val["f1"], test_top1=test["top1"],
                   test_top5=test["top5"], test_f1=test["f1"], train_time_s=round(train_time))
    path = "artifacts/results.csv"; new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary)); 
        if new: w.writeheader()
        w.writerow(summary)
    print("SUMMARY", summary)
    return summary
