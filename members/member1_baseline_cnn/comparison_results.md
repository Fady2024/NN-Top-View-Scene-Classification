# Member 1 — Baseline CNN Comparison Results (Kaggle GPU T4 x2)

| Model | Split | Train / Val Samples | Best Val Acc | Best Epoch |
| :--- | :--- | :---: | :---: | :---: |
| `vgg_style` | `70_30` | 8,032 / 3,444 | `0.9094` | 37 |
| `vgg_style` | `80_20` | 9,180 / 2,296 | `0.9268` | 38 |
| **`vgg_style`** | **`85_15`** | **9,756 / 1,720** | **`0.9297`** | **33** |
| `vgg_style` | `90_10` | 10,328 / 1,148 | `0.9286` | 36 |
| `simple_cnn` | `70_30` | 8,032 / 3,444 | `0.9039` | 37 |
| `simple_cnn` | `80_20` | 9,180 / 2,296 | `0.9120` | 34 |
| `simple_cnn` | `85_15` | 9,756 / 1,720 | `0.9122` | 38 |
| `simple_cnn` | `90_10` | 10,328 / 1,148 | `0.9111` (`0.9112` in history) | 36 |

## Winner Per-Class Accuracy (`vgg_style`, `85_15`, `val_acc = 0.9297`)
- `baseball_field`: 0.9130
- `beach`: 0.9879
- `dense_residential`: 0.8916
- `farmland`: 0.9187
- `forest`: 0.9437
- `harbor`: 0.9877
- `medium_residential`: 0.9054
- `parking_lot`: 0.9817
- `river`: 0.8434
- `sparse_residential`: 0.9000
- `storage_tanks`: 0.9497

## Conclusion for Report
- **Selected Model:** `VGGStyleCNN` (`vgg_style`, 288,875 parameters) outperformed `SimpleCNN` (391,723 parameters) across every split.
- **Selected Split:** `85/15` achieved the highest validation accuracy (**92.97%**), beating `70/30`, `80/20`, and `90/10` (`member1_results.zip` exported `85/15` with `1,720` validation samples).
