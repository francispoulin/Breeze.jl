## Transpose kernel, one call on 512³ arrays (mean of 100 calls)

| Element type | `permutedims!` ms | `batched_transpose!` ms | `copyto!` ms | Speedup | Tiled / copy |
|---|---|---|---|---|---|
| ComplexF32 | 6.184 | 1.555 | 1.562 | 3.98× | 0.996 |
| ComplexF64 | 7.404 | 3.170 | 3.121 | 2.34× | 1.016 |

## Pressure solve (mean of 50 solves per run)

| Model | GPUs | Transposes per solve | Before ms | After ms | Saved ms | Expected saving ms | Speedup | Run-to-run spread (before / after) |
|---|---|---|---|---|---|---|---|---|
| Anelastic | 1 | 0 | 16.79 | 16.77 | 0.02 | 0.00 | 1.001× | 0.2% / 0.0% |
| Anelastic | 2 | 4 | 72.67 | 54.17 | 18.50 | 18.51 | 1.341× | 0.0% / 0.1% |
| Anelastic | 4 | 4 | 67.90 | 49.54 | 18.36 | 18.51 | 1.371× | 1.7% / 1.6% |
| Nonhydrostatic | 1 | 0 | 32.93 | 32.81 | 0.13 | 0.00 | 1.004× | 0.7% / 0.0% |
| Nonhydrostatic | 2 | 4 | 84.56 | 66.24 | 18.31 | 18.51 | 1.276× | 0.0% / 0.1% |
| Nonhydrostatic | 4 | 4 | 77.32 | 58.99 | 18.33 | 18.51 | 1.311× | 0.1% / 0.0% |

## Time step (100 timed steps per run)

| Model | GPUs | Transposes per step | Before ms | After ms | Saved ms | Expected saving ms | Speedup | Run-to-run spread (before / after) |
|---|---|---|---|---|---|---|---|---|
| Anelastic | 1 | 0 | 211.5 | 211.6 | -0.1 | 0.0 | 1.000× | 0.1% / 0.1% |
| Anelastic | 2 | 12 | 390.9 | 335.1 | 55.8 | 55.5 | 1.166× | 0.7% / 0.4% |
| Anelastic | 4 | 12 | 364.4 | 309.1 | 55.3 | 55.5 | 1.179× | 0.2% / 0.1% |
| Nonhydrostatic | 1 | 0 | 212.3 | 212.4 | -0.1 | 0.0 | 0.999× | 0.0% / 0.1% |
| Nonhydrostatic | 2 | 12 | 380.2 | 324.4 | 55.7 | 55.5 | 1.172× | 0.3% / 0.0% |
| Nonhydrostatic | 4 | 12 | 357.8 | 301.8 | 56.0 | 55.5 | 1.185× | 0.5% / 0.1% |
