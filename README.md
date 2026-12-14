# Intel Scenes: Practical Customization in Deep Learning (PyTorch)

Custom activations (Swish, HardSwish with custom backward), layers (ResidualConv, Squeeze-Excite), losses
(label smoothing, focal) and metrics (macro-F1, Top-k) on the Intel Image Classification dataset (6 scene classes),
with controlled ablations, transfer learning, error analysis, benchmarking and export.

**Report:** [report.md](report.md)

## Submission info
- Repo (public): https://github.com/RobertJBorik/intel-scenes-customization-final
- **Graded code/results commit:** `1de29ad2f52f079d38a5a67e73cf01e86a0f0c02`
- Tag/release: `v1.0-submission` (points at the final commit, which differs from the commit above only by this README)

## Environment setup
Run on Google Colab (T4 GPU) with PyTorch/torchvision.

## Run commands (one line each)
Add `--data-root /path/to/intel` (folder containing `seg_train/` and `seg_test/`) to use a local copy; otherwise the data downloads via `kagglehub`. Delete `artifacts/results.csv` before a clean re-run.

## Results (test set; checkpoint chosen by best validation macro-F1)
| name           |   epochs |         params |   val_top1 |   val_f1 |   test_top1 |   test_f1 |
|:---------------|---------:|---------------:|-----------:|---------:|------------:|----------:|
| baseline_cnn   |       12 |    1.17476e+06 |     0.9145 |   0.9155 |      0.9007 |    0.902  |
| augmented_cnn  |       12 |    1.17476e+06 |     0.9152 |   0.9167 |      0.9087 |    0.9098 |
| mnv3s_frozen   |        6 | 6150           |     0.9238 |   0.9257 |      0.9193 |    0.9217 |
| mnv3s_finetune |        8 |    1.52401e+06 |     0.943  |   0.9442 |      0.942  |    0.943  |
| customnet_v1   |       12 |    1.18628e+06 |     0.9195 |   0.9207 |      0.906  |    0.9077 |

`params` = trainable parameters (the frozen model trains only its head). Seed 42, single run.

## Ablations (augmentation on, same seed/data/optimizer, 12 epochs)
### Activation ablation

| name                        |      params |   val_top1 |   val_f1 |   test_top1 |   test_f1 |   train_time_s |
|:----------------------------|------------:|-----------:|---------:|------------:|----------:|---------------:|
| ReLU (control)              | 1.17476e+06 |     0.9152 |   0.9167 |      0.9087 |    0.9098 |            690 |
| Swish                       | 1.17476e+06 |     0.9088 |   0.9102 |      0.905  |    0.9062 |            688 |
| HardSwish (custom backward) | 1.17476e+06 |     0.911  |   0.9124 |      0.9027 |    0.904  |            711 |

### Loss ablation

| name                      |      params |   val_top1 |   val_f1 |   test_top1 |   test_f1 |   train_time_s |
|:--------------------------|------------:|-----------:|---------:|------------:|----------:|---------------:|
| Cross-entropy (control)   | 1.17476e+06 |     0.9152 |   0.9167 |      0.9087 |    0.9098 |            690 |
| Label smoothing (eps=0.1) | 1.17476e+06 |     0.9202 |   0.9214 |      0.9093 |    0.9106 |            714 |
| Focal (gamma=2)           | 1.17476e+06 |     0.9103 |   0.9117 |      0.9083 |    0.9097 |            688 |

### Layer ablation

| name                  |      params |   val_top1 |   val_f1 |   test_top1 |   test_f1 |   train_time_s |
|:----------------------|------------:|-----------:|---------:|------------:|----------:|---------------:|
| Plain convs (control) | 1.17476e+06 |     0.9152 |   0.9167 |      0.9087 |    0.9098 |            690 |
| ResidualConv + SE     | 1.18628e+06 |     0.9138 |   0.9149 |      0.9047 |    0.9058 |            685 |



## Benchmark (batch 1, 224x224, Colab VM; relative comparison)
| name           |   total_params |   size_mb |   cpu_ms |   test_top1 |   test_f1 |
|:---------------|---------------:|----------:|---------:|------------:|----------:|
| baseline_cnn   |        1174758 |      4.71 |     30.9 |       0.901 |     0.902 |
| customnet_v1   |        1186282 |      4.75 |     49.9 |       0.906 |     0.908 |
| mnv3s_finetune |        1524006 |      6.17 |     10.3 |       0.942 |     0.943 |

## Artifacts
| What | Where |
|---|---|
| Per-run results | `artifacts/results.csv` |
| Ablation tables | `artifacts/ablation_tables.md` |
| Training histories (loss, Top-1/Top-5, macro-F1) | `artifacts/logs/*_history.json` |
| Test predictions | `artifacts/logs/*_test_preds.npz` |
| Plots (curves, confusion matrix, error grids) | `artifacts/plots/` |
| Confusion/classification report | `artifacts/confusion_report.txt` |
| Benchmark | `artifacts/benchmark.csv` |
| Exported model (TorchScript) | `artifacts/export/mnv3s_finetune.torchscript` |
| Checkpoints (`.pt`, not in git) | produced in `checkpoints/` by `src.run` |

![Training curves](artifacts/plots/curves_main.png)
![Confusion matrix](artifacts/plots/cm_mnv3s_finetune.png)

## Layout
`src/` (data, components, models, train, run, analyze) · `tests/` · `artifacts/` · `report.md`
