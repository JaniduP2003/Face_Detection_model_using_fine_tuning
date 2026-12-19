# Train-2 vs Train-3

Single class: `face`. Base model: `yolo26n.pt`. Metrics are the best epoch (by mAP50-95) on the validation set.

## Settings (only the differences)

| Setting | Train-2 | Train-3 |
|---|---|---|
| epochs | 50 | 35 |
| patience | 100 | 10 |
| batch | 16 | 32 |
| imgsz | 1024 | **1280** |
| tile | false | 768 |

## Results

| Metric | Train-2 (epoch 42) | Train-3 (epoch 25) | Change |
|---|---|---|---|
| Precision | 0.836 | 0.848 | +0.012 |
| Recall | 0.622 | 0.686 | **+0.064** |
| mAP50 | 0.716 | 0.772 | **+0.056** |
| mAP50-95 | 0.380 | 0.416 | **+0.036** |

Last epoch: Train-2 mAP50-95 0.376 (epoch 50), Train-3 0.414 (epoch 35).

| Loss (last epoch) | Train-2 | Train-3 |
|---|---|---|
| train box | 1.600 | 1.457 |
| train cls | 0.855 | 0.785 |
| val box | 1.712 | 1.510 |
| val cls | 0.976 | 0.878 |

Training time: Train-2 10,651 s (~2.96 h), Train-3 29,327 s (~8.15 h), about 2.8x longer.

## Takeaways

- Train-3 is better on every metric. Most of the gain is recall (finds more faces); precision barely moved.
- Both runs plateau: Train-2 peaked at epoch 42 of 50, and Train-3 peaked at epoch 25 of 35 and flattened. More epochs will not help much.
- Val loss is lower in Train-3 and tracks train loss closely, so there is no sign of overfitting.
- The gain probably comes from the larger image size (1280) and tiling, which help small faces. The cost is much slower training and slower inference at 1280.

## Files

| | Train-2 | Train-3 |
|---|---|---|
| Best weights | `ONIX/best.pt`, `waights/best.pt` | `runs/detect/train/weights/best.pt` |
| ONNX | `ONIX/best.onnx` (1024), `ONIX/best_640.onnx` | `best_1024.onnx`, `best_640.onnx` |

**Warning:** `Train-3/best.pt` is byte-identical (same md5) to `Train-2/ONIX/best.pt`. It is the Train-2 model, not Train-3. The real Train-3 weights are in `Train-3/runs/detect/train/weights/best.pt`. The two Train-3 ONNX files have different checksums from Train-2's, but their sizes match Train-2's exactly, so check which weights they were exported from. The ONNX export size (1024 vs 1280) also does not match the 1280 training size.
