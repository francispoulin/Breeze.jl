| Dynamics | GPUs | Before s/step | After s/step | Change | Speedup | Run-to-run spread (before / after) | Peak MiB per rank (before → after) | Weak efficiency 1→2 GPUs (before → after) |
|---|---|---|---|---|---|---|---|---|
| Anelastic | 1 | 0.2964 | 0.2124 | -28.3% | 1.395× | 0.4% / 0.1% | 16,072 → 16,072 |  |
| Anelastic | 2 | 0.4779 | 0.3920 | -18.0% | 1.219× | 1.4% / 1.0% | 21,300 → 21,300 | 62.0% → 54.2% |
| Compressible explicit | 1 | 0.2722 | 0.1888 | -30.6% | 1.442× | 0.0% / 0.1% | 16,790 → 16,790 |  |
| Compressible explicit | 2 | 0.2834 | 0.1999 | -29.5% | 1.418× | 0.1% / 0.0% | 17,820 → 17,820 | 96.0% → 94.4% |
| Compressible split-explicit | 1 | 1.0545 | 0.9698 | -8.0% | 1.087× | 0.0% / 0.1% | 26,006 → 26,006 |  |
| Compressible split-explicit | 2 | 1.1166 | 1.0345 | -7.4% | 1.079× | 0.0% / 0.2% | 27,422 → 27,422 | 94.4% → 93.7% |
