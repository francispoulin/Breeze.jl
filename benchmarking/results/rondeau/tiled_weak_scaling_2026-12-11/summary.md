| Model | GPUs | Runs (before/tiled) | Step ms: before | tiled | Saved | Solve ms: before | tiled | Saved × 3 solves | Step efficiency: before | tiled | Solve efficiency: before | tiled |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Anelastic | 1 (1×1 distributed) | 3/3 | 303.1 | 247.4 | 55.7 | 46.68 | 28.36 | 54.9 | 100% | 100% | 100% | 100% |
| Anelastic | 2 | 3/3 | 390.8 | 335.0 | 55.8 | 72.56 | 54.21 | 55.0 | 78% | 74% | 64% | 52% |
| Anelastic | 4 | 3/3 | 364.4 | 309.8 | 54.6 | 65.51 | 47.29 | 54.7 | 83% | 80% | 71% | 60% |
| Nonhydrostatic | 1 (1×1 distributed) | 3/3 | 291.0 | 236.6 | 54.4 | 58.95 | 40.54 | 55.2 | 100% | 100% | 100% | 100% |
| Nonhydrostatic | 2 | 3/3 | 379.0 | 323.9 | 55.1 | 84.54 | 66.22 | 55.0 | 77% | 73% | 70% | 61% |
| Nonhydrostatic | 4 | 3/3 | 357.6 | 301.8 | 55.8 | 77.33 | 59.01 | 55.0 | 81% | 78% | 76% | 69% |

| Model | 1 GPU, serial solver: step ms (2026-12-06, before and after) |
|---|---:|
| Anelastic | 211.6 |
| Nonhydrostatic | 212.4 |
