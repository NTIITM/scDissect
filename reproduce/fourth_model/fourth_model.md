# Key findings per model (31 settings)

| quantity | geneformer | scgpt | scfoundation | tgpt |
|---|---|---|---|---|
| 3.1 late cell-type share rises | 31/31 | 31/31 | 31/31 | 31/31 |
| 3.1 median pre -> ft | 0.33 -> 0.63 | 0.38 -> 0.73 | 0.40 -> 0.69 | 0.32 -> 0.47 |
| 3.2 input > Q/K and V/O | 31/31 | 31/31 | 31/31 | 28/31 |
| 3.3 all-layer uniform drop (ft, median) | 0.69 | 0.72 | 0.75 | 0.11 |
| 3.3 single-layer/all-layer smaller after FT | 31/31 | 29/31 | 29/31 | 23/31 |
| 3.4 head votes for B higher after FT | 30/30 | 30/30 | 29/29 | 21/31 |
| 3.4 votes for B median pre -> ft | 0.43 -> 0.65 | 0.45 -> 0.69 | 0.47 -> 0.74 | 0.50 -> 0.55 |
| 3.4 inherited > not inherited | 30/30 | 30/30 | 29/29 | 31/31 |
| 3.5 specific correction higher after FT | 29/30 | 31/31 | 28/30 | 2/31 |
| 3.5 specific correction median pre -> ft | 0.09 -> 0.28 | 0.07 -> 0.24 | 0.07 -> 0.18 | 0.18 -> 0.09 |
| 3.6 agreement with other models rises | 73/84 | 74/84 | 73/84 | 52/84 |
| 3.6 agreement median pre -> ft | 0.83 -> 0.92 | 0.81 -> 0.91 | 0.83 -> 0.92 | 0.80 -> 0.84 |
| 3.6 attention correlation with other models (median) | 0.06 | -0.01 | 0.04 | 0.02 |
| 3.6 attention correlation between own seeds (median) | 0.83 | 0.64 | 0.56 | 0.78 |
