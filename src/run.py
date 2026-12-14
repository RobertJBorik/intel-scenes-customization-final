"""Examples: python -m src.run --exp baseline_cnn | --exp ablations | --exp all"""
import argparse, os
import torch.nn as nn
from src.models import ScenesCNN, TransferNet, CustomNet
from src.components import LabelSmoothingCrossEntropy, FocalLossMulticlass
from src.train import run_experiment

CE = nn.CrossEntropyLoss
LS = lambda: LabelSmoothingCrossEntropy(0.1)
FOCAL = lambda: FocalLossMulticlass(gamma=2.0)
FROZEN = lambda m: m.param_groups(2e-3)
FT = lambda m: m.param_groups(2e-3, 3e-4)

# name: (model_fn, loss_factory, augmentation, epochs, param_groups_fn)
EXPS = {
    "baseline_cnn":      (lambda: ScenesCNN("relu"), CE, False, 12, None),
    "augmented_cnn":     (lambda: ScenesCNN("relu"), CE, True, 12, None),
    "mnv3s_frozen":      (lambda: TransferNet("mobilenet_v3_small", freeze=True), CE, True, 6, FROZEN),
    "mnv3s_finetune":    (lambda: TransferNet("mobilenet_v3_small", freeze=False), CE, True, 8, FT),
    "customnet_v1":      (lambda: CustomNet("hardswish"), CE, True, 12, None),
    "abl_act_swish":     (lambda: ScenesCNN("swish"), CE, True, 12, None),
    "abl_act_hardswish": (lambda: ScenesCNN("hardswish"), CE, True, 12, None),
    "abl_loss_ls01":     (lambda: ScenesCNN("relu"), LS, True, 12, None),
    "abl_loss_focal":    (lambda: ScenesCNN("relu"), FOCAL, True, 12, None),
    "abl_layer_resse":   (lambda: ScenesCNN("relu", res_se=True), CE, True, 12, None),
}
GROUPS = {"ablations": ["augmented_cnn", "abl_act_swish", "abl_act_hardswish",
                        "abl_loss_ls01", "abl_loss_focal", "abl_layer_resse"],
          "all": list(EXPS)}

def find_dirs(root=None):
    if root is None:
        import kagglehub
        root = kagglehub.dataset_download("puneet6060/intel-image-classification")
    for tr, te in [("seg_train/seg_train", "seg_test/seg_test"), ("seg_train", "seg_test")]:
        if os.path.isdir(f"{root}/{tr}/buildings"):
            return f"{root}/{tr}", f"{root}/{te}"
    raise FileNotFoundError(f"No seg_train/seg_test under {root}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="experiment name, 'ablations' or 'all'")
    ap.add_argument("--data-root", default=None, help="folder containing seg_train/ and seg_test/")
    ap.add_argument("--num-workers", type=int, default=2)
    a = ap.parse_args()
    names = GROUPS.get(a.exp, [a.exp])
    for n in names:
        if n not in EXPS: ap.error(f"unknown experiment {n!r}; choose from {sorted(EXPS)} or {sorted(GROUPS)}")
    tr, te = find_dirs(a.data_root)
    for n in names:
        mf, lf, aug, ep, pg = EXPS[n]
        run_experiment(n, mf, lf(), tr, te, aug=aug, epochs=ep, num_workers=a.num_workers, param_groups_fn=pg)

if __name__ == "__main__":
    main()
