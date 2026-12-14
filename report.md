# Intel Scenes: Practical Customization in PyTorch: Final Report

## 1. Goal and setup
Scene recognizer (buildings, forest, glacier, mountain, sea, street) for field devices. Data: Intel Image Classification, 224x224 inputs, ImageNet normalization, 10% stratified validation split from train (seed 42), official test set held out. Training: AdamW (lr 2e-3, wd 5e-4), batch size 64, OneCycle schedule, mixed precision, 12 epochs unless noted. The checkpoint with the best validation macro-F1 is used; test metrics come from that checkpoint. Single seed (42) throughout. Per-epoch training curves are shown for the best model (fine-tuned MobileNetV3-Small); the other models' results are in `artifacts/results.csv`.

## 2. Design choices
- **Activations:** Swish (optionally learnable beta) and a HardSwish built as a custom `autograd.Function` with a hand-written backward, verified with `gradcheck` in float64. HardSwish is cheap on mobile hardware; Swish is smoother.
- **Layers:** ResidualConv computes x + alpha * Dropout(BN(Act(Conv(x)))) with learnable alpha = exp(log_alpha), initialized at 0.1 so blocks start near identity. Squeeze-Excite (r=16) adds channel attention. In the "with" variant, ResidualConv + SE replaces the second conv of each stage, so parameters stay about equal (1.17M vs 1.19M).
- **Losses:** cross-entropy; label smoothing (eps=0.1) to reduce over-confidence; focal loss (gamma=2, one-vs-rest sigmoid form) to down-weight easy examples.
- **Transfer:** ImageNet-pretrained MobileNetV3-Small with a new 6-class head; frozen (head only) vs full fine-tune (head lr 2e-3, backbone lr 3e-4).

## 3. Results (test set)
| Model | Trainable params | Test acc | Test macro-F1 |
|---|---|---|---|
| Baseline CNN (no aug) | 1.17M | 90.1% | 0.902 |
| Augmented CNN | 1.17M | 90.9% | 0.910 |
| MobileNetV3-S, frozen | 6,150 | 91.9% | 0.922 |
| MobileNetV3-S, fine-tuned | 1.52M | **93.8%** | **0.939** |
| CustomNet (HardSwish + ResidualConv/SE) | 1.19M | 90.6% | 0.908 |

Augmentation gave about +0.8 points over the baseline. Transfer learning gave the largest gain: a frozen backbone with 6k trainable parameters beat both from-scratch CNNs. CustomNet tied with the augmented CNN. The best model is the fine-tuned MobileNetV3-Small.

## 4. Ablations (augmented, same seed/data/optimizer, 12 epochs)
| Ablation | Variant | Test acc | Test macro-F1 |
|---|---|---|---|
| Activation | ReLU | 90.9% | 0.910 |
| | Swish | 90.5% | 0.906 |
| | HardSwish | 90.3% | 0.904 |
| Loss | Cross-entropy | 90.9% | 0.910 |
| | Label smoothing 0.1 | 90.9% | 0.911 |
| | Focal (gamma=2) | 90.8% | 0.910 |
| Layer | Plain convs | 90.9% | 0.910 |
| | ResidualConv + SE | 90.5% | 0.906 |

**Takeaways.** All variants fall within about 0.6 points. With 3,000 test images the standard error is about 0.5 points, and this is a single seed, so none of these differences is established. Label smoothing had the best validation score (+0.5 over CE) but no clear test gain. Focal loss targets class imbalance, and this dataset is roughly balanced, which plausibly explains why it did not help. ResidualConv + SE did not help at this small depth and short schedule. The custom components are correct and tested, but at this scale they did not beat a ReLU baseline; pretrained features mattered far more.

## 5. Error analysis
<<FILL: top confusion pairs with counts from artifacts/confusion_report.txt. Then 3-5 sentences on what the misclassified images in artifacts/plots/errors*.png actually show: lighting/haze, snow or rock texture, horizon line, background clutter. Describe only what you see.>>

## 6. Recommendations
- **Mobile / embedded:** fine-tuned MobileNetV3-Small: <<FILL: size_mb and cpu_ms from artifacts/benchmark.csv>>, with the best accuracy of all models tested. Exported as TorchScript in `artifacts/export/`.
- **Desktop / server:** the same model is already accurate and fast; a larger backbone such as ResNet-18 was not tested, so I make no claim about it.

## 7. Limitations
Single seed; small, shallow from-scratch networks; short schedules (12 epochs). A multi-seed study and longer training would be needed to resolve differences under 1 point. CPU latency was measured on a 2-core Colab VM and is only a relative comparison.
