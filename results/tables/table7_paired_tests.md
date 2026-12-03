| Comparison | Prompt error | Apples | Mean ΔIoU | 95% CI low | 95% CI high | Apples where 1st is better | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| SAM click + 1 bg − SAM box | 0% | 5293 | 0.011 | 0.006 | 0.016 | 59% | 7.3e-29 |
| SAM click + 1 bg − SAM box | 25% | 5293 | 0.025 | 0.021 | 0.030 | 64% | 2.4e-68 |
| SAM click + 1 bg − SAM box | 50% | 5293 | 0.267 | 0.260 | 0.274 | 87% | 0.0e+00 |
| SAM single click − SAM box | 0% | 5293 | -0.012 | -0.016 | -0.007 | 41% | 2.2e-33 |
| SAM single click − SAM box | 25% | 5293 | 0.002 | -0.002 | 0.006 | 49% | 9.1e-01 |
| SAM single click − SAM box | 50% | 5293 | 0.249 | 0.242 | 0.256 | 85% | 0.0e+00 |
| SAM click + 1 bg − SAM single click | 0% | 5293 | 0.022 | 0.019 | 0.026 | 66% | 5.6e-134 |
| SAM click + 1 bg − SAM single click | 25% | 5293 | 0.024 | 0.021 | 0.027 | 67% | 2.3e-129 |
| SAM click + 1 bg − SAM single click | 50% | 5293 | 0.018 | 0.015 | 0.021 | 67% | 6.2e-112 |
| SAM box − GrabCut box (seeded) | 0% | 5293 | 0.094 | 0.090 | 0.098 | 74% | 0.0e+00 |
| SAM box − GrabCut box (seeded) | 25% | 5293 | 0.199 | 0.195 | 0.203 | 90% | 0.0e+00 |
| SAM box − GrabCut box (seeded) | 50% | 5293 | 0.087 | 0.082 | 0.092 | 70% | 2.5e-228 |
| SAM 2 box − SAM box | 0% | 5293 | -0.007 | -0.009 | -0.004 | 49% | 2.3e-02 |
| SAM 2 box − SAM box | 25% | 5293 | -0.035 | -0.037 | -0.032 | 32% | 3.0e-200 |
| SAM 2 box − SAM box | 50% | 5293 | -0.023 | -0.028 | -0.019 | 42% | 8.2e-25 |
| SAM 2 single click − SAM single click | 0% | 5293 | 0.012 | 0.008 | 0.016 | 56% | 4.3e-28 |
| SAM 2 single click − SAM single click | 25% | 5293 | 0.015 | 0.012 | 0.018 | 56% | 4.7e-29 |
| SAM 2 single click − SAM single click | 50% | 5293 | 0.022 | 0.019 | 0.025 | 57% | 4.2e-44 |
| SAM 2 click + 1 bg − SAM click + 1 bg | 0% | 5293 | 0.003 | -0.001 | 0.007 | 59% | 2.2e-29 |
| SAM 2 click + 1 bg − SAM click + 1 bg | 25% | 5293 | 0.005 | 0.002 | 0.008 | 58% | 2.1e-20 |
| SAM 2 click + 1 bg − SAM click + 1 bg | 50% | 5293 | 0.017 | 0.013 | 0.020 | 59% | 7.6e-40 |
