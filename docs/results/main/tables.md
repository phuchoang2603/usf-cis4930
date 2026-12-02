# Results

Latency ratio = method modeled latency ÷ `M2 tuned greedy` modeled latency on the same graph (below 1 is better). Spread is the interquartile range. Cap = 8 evaluator calls per op unless a method sets its own. Modeled latency, not hardware time.

## Latency ÷ M0 default

Median, interquartile range and geometric mean of modeled latency ÷ `M0 default` on the same graph, and total evaluator calls ÷ total ops. The `official` rows are the report's Table 3.

| Split | Method | Runs | Median | Spread | Geomean | Calls/op |
| --- | --- | --- | --- | --- | --- | --- |
| official | M0 default | 19 | 1.000 | 1.000–1.000 | 1.000 | 0.02 |
| official | M1 random search | 19 × 3 | 1.000 | 0.891–1.000 | 0.926 | 8.00 |
| official | M2 tuned greedy | 19 | 0.855 | 0.722–0.939 | 0.829 | 2.41 |
| official | M2 greedy at 1x cap | 19 | 0.900 | 0.857–0.970 | 0.897 | 0.95 |
| official | M4 transferable RL | 19 × 3 | 0.874 | 0.750–0.939 | 0.839 | 0.66 |
| official | M4-GO | 19 × 3 | 0.886 | 0.806–0.962 | 0.852 | 0.53 |
| official | M5 beam | 19 | 0.908 | 0.750–0.982 | 0.835 | 0.91 |
| official | M5 + MatMul chains | 19 | 0.853 | 0.694–0.954 | 0.793 | 0.88 |
| official | M5 original, uncapped (reference) | 19 | 0.927 | 0.750–0.982 | 0.838 | 12.00 |
| official | Upper bound (10x cap) | 19 | 0.855 | 0.701–0.939 | 0.826 | 79.22 |
| test | M0 default | 100 | 1.000 | 1.000–1.000 | 1.000 | 0.02 |
| test | M1 random search | 100 × 3 | 0.940 | 0.783–1.000 | 0.873 | 8.00 |
| test | M2 tuned greedy | 100 | 0.804 | 0.672–0.928 | 0.767 | 2.32 |
| test | M4 transferable RL | 100 × 3 | 0.839 | 0.684–0.937 | 0.780 | 0.59 |
| test | M4-GO | 100 × 3 | 0.829 | 0.695–0.931 | 0.782 | 0.51 |
| test | M5 beam | 100 | 0.934 | 0.820–0.985 | 0.851 | 0.81 |
| test | M5 + MatMul chains | 100 | 0.877 | 0.726–0.945 | 0.804 | 0.87 |
| test | Upper bound (10x cap) | 100 | 0.804 | 0.672–0.928 | 0.767 | 79.20 |
| transfer | M0 default | 100 | 1.000 | 1.000–1.000 | 1.000 | 0.02 |
| transfer | M1 random search | 100 × 3 | 1.000 | 0.764–1.000 | 0.847 | 8.00 |
| transfer | M2 tuned greedy | 100 | 0.864 | 0.667–0.950 | 0.769 | 1.94 |
| transfer | M4 transferable RL | 100 × 3 | 0.880 | 0.737–0.966 | 0.789 | 0.58 |
| transfer | M4-GO | 100 × 3 | 0.878 | 0.716–0.962 | 0.787 | 0.51 |
| transfer | M5 beam | 100 | 0.943 | 0.684–0.998 | 0.752 | 0.70 |
| transfer | M5 + MatMul chains | 100 | 0.850 | 0.613–0.992 | 0.719 | 0.73 |
| transfer | Upper bound (10x cap) | 100 | 0.859 | 0.667–0.950 | 0.767 | 79.49 |
| hardware | M0 default | 100 | 1.000 | 1.000–1.000 | 1.000 | 0.02 |
| hardware | M1 random search | 100 × 3 | 1.000 | 0.905–1.000 | 0.924 | 8.00 |
| hardware | M2 tuned greedy | 100 | 0.843 | 0.564–0.916 | 0.706 | 2.59 |
| hardware | M4 transferable RL | 100 × 3 | 0.854 | 0.564–0.931 | 0.720 | 0.67 |
| hardware | M4-GO | 100 × 3 | 0.860 | 0.566–0.963 | 0.732 | 0.64 |
| hardware | M5 beam | 100 | 0.991 | 0.566–1.000 | 0.765 | 1.00 |
| hardware | M5 + MatMul chains | 100 | 0.920 | 0.625–0.971 | 0.770 | 1.49 |
| hardware | Upper bound (10x cap) | 100 | 0.843 | 0.564–0.916 | 0.703 | 79.16 |

## Main comparison

| Method | Split | Graphs | Seeds | Valid | Median ratio | Spread | Median calls | Over cap | Median wall ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 default | hardware | 100 | 1 | 100% | 1.186 | 1.092–1.774 | 1 | 0 | 0.9 |
| M0 default | official | 19 | 1 | 100% | 1.170 | 1.065–1.385 | 1 | 0 | 1.0 |
| M0 default | test | 100 | 1 | 100% | 1.243 | 1.078–1.488 | 1 | 0 | 0.9 |
| M0 default | transfer | 100 | 1 | 100% | 1.157 | 1.052–1.500 | 1 | 0 | 0.9 |
| M1 random search | hardware | 100 | 3 | 100% | 1.105 | 1.029–1.581 | 244 | 0 | 571.3 |
| M1 random search | official | 19 | 3 | 100% | 1.091 | 1.029–1.170 | 488 | 0 | 3645.4 |
| M1 random search | test | 100 | 3 | 100% | 1.075 | 1.006–1.180 | 240 | 0 | 509.1 |
| M1 random search | transfer | 100 | 3 | 100% | 1.068 | 1.024–1.147 | 236 | 0 | 507.8 |
| M2 tuned greedy | hardware | 100 | 1 | 100% | 1.000 | 1.000–1.000 | 90.5 | 0 | 40.8 |
| M2 tuned greedy | official | 19 | 1 | 100% | 1.000 | 1.000–1.000 | 114 | 0 | 81.7 |
| M2 tuned greedy | test | 100 | 1 | 100% | 1.000 | 1.000–1.000 | 77 | 0 | 21.8 |
| M2 tuned greedy | transfer | 100 | 1 | 100% | 1.000 | 1.000–1.000 | 70 | 0 | 36.8 |
| M2 greedy at 1x cap | official | 19 | 1 | 100% | 1.031 | 1.000–1.103 | 50 | 0 | 67.8 |
| M4 transferable RL | hardware | 100 | 3 | 100% | 1.000 | 1.000–1.015 | 23.5 | 0 | 25.8 |
| M4 transferable RL | official | 19 | 3 | 100% | 1.000 | 1.000–1.009 | 29 | 0 | 37.3 |
| M4 transferable RL | test | 100 | 3 | 100% | 1.000 | 1.000–1.000 | 20 | 0 | 24.9 |
| M4 transferable RL | transfer | 100 | 3 | 100% | 1.000 | 1.000–1.006 | 19 | 0 | 23.8 |
| M4-GO | hardware | 100 | 3 | 100% | 1.000 | 1.000–1.016 | 18 | 0 | 17.1 |
| M4-GO | official | 19 | 3 | 100% | 1.000 | 1.000–1.014 | 21 | 0 | 39.3 |
| M4-GO | test | 100 | 3 | 100% | 1.000 | 1.000–1.000 | 16 | 0 | 16.7 |
| M4-GO | transfer | 100 | 3 | 100% | 1.000 | 1.000–1.001 | 19 | 0 | 16.4 |
| M5 beam | hardware | 100 | 1 | 100% | 1.069 | 1.000–1.144 | 13 | 0 | 8.3 |
| M5 beam | official | 19 | 1 | 100% | 1.031 | 0.905–1.091 | 37 | 0 | 17.0 |
| M5 beam | test | 100 | 1 | 100% | 1.087 | 0.982–1.244 | 16.5 | 0 | 6.3 |
| M5 beam | transfer | 100 | 1 | 100% | 1.021 | 0.951–1.086 | 22 | 0 | 13.3 |
| M5 + MatMul chains | hardware | 100 | 1 | 100% | 1.071 | 1.000–1.157 | 24.5 | 0 | 9.5 |
| M5 + MatMul chains | official | 19 | 1 | 100% | 1.011 | 0.863–1.057 | 45 | 0 | 17.8 |
| M5 + MatMul chains | test | 100 | 1 | 100% | 1.005 | 0.919–1.175 | 19.5 | 0 | 6.6 |
| M5 + MatMul chains | transfer | 100 | 1 | 100% | 1.000 | 0.878–1.028 | 23 | 0 | 16.8 |
| M5 original, uncapped (reference) | official | 19 | 1 | 100% | 1.025 | 0.955–1.103 | 182 | 6 | 179.6 |
| Upper bound (10x cap) | hardware | 100 | 1 | 100% | 1.000 | 1.000–1.000 | 2440 | 100 | 2783.6 |
| Upper bound (10x cap) | official | 19 | 1 | 100% | 1.000 | 1.000–1.000 | 4880 | 19 | 6055.0 |
| Upper bound (10x cap) | test | 100 | 1 | 100% | 1.000 | 1.000–1.000 | 2400 | 100 | 2416.4 |
| Upper bound (10x cap) | transfer | 100 | 1 | 100% | 1.000 | 1.000–1.000 | 2360 | 100 | 2320.9 |

## Breakdown by class

| Method | Class | Value | Graphs × seeds | Median ratio | Spread |
| --- | --- | --- | --- | --- | --- |
| M0 default | family | attention | 50 | 1.127 | 1.058–1.266 |
| M0 default | family | fanout | 50 | 1.218 | 1.019–1.474 |
| M0 default | family | gated_mlp | 50 | 1.377 | 1.150–1.672 |
| M0 default | family | mixed | 50 | 1.151 | 1.074–1.384 |
| M0 default | family | official | 19 | 1.170 | 1.065–1.385 |
| M0 default | family | pointwise_dag | 50 | 1.262 | 1.032–1.747 |
| M0 default | family | residual_mlp | 50 | 1.255 | 1.088–1.651 |
| M1 random search | family | attention | 150 | 1.086 | 1.034–1.144 |
| M1 random search | family | fanout | 150 | 1.034 | 1.004–1.122 |
| M1 random search | family | gated_mlp | 150 | 1.154 | 1.047–1.314 |
| M1 random search | family | mixed | 150 | 1.057 | 1.006–1.151 |
| M1 random search | family | official | 57 | 1.091 | 1.029–1.170 |
| M1 random search | family | pointwise_dag | 150 | 1.042 | 1.000–1.156 |
| M1 random search | family | residual_mlp | 150 | 1.101 | 1.051–1.474 |
| M2 tuned greedy | family | attention | 50 | 1.000 | 1.000–1.000 |
| M2 tuned greedy | family | fanout | 50 | 1.000 | 1.000–1.000 |
| M2 tuned greedy | family | gated_mlp | 50 | 1.000 | 1.000–1.000 |
| M2 tuned greedy | family | mixed | 50 | 1.000 | 1.000–1.000 |
| M2 tuned greedy | family | official | 19 | 1.000 | 1.000–1.000 |
| M2 tuned greedy | family | pointwise_dag | 50 | 1.000 | 1.000–1.000 |
| M2 tuned greedy | family | residual_mlp | 50 | 1.000 | 1.000–1.000 |
| M2 greedy at 1x cap | family | official | 19 | 1.031 | 1.000–1.103 |
| M4 transferable RL | family | attention | 150 | 1.000 | 1.000–1.010 |
| M4 transferable RL | family | fanout | 150 | 1.000 | 1.000–1.015 |
| M4 transferable RL | family | gated_mlp | 150 | 1.000 | 1.000–1.000 |
| M4 transferable RL | family | mixed | 150 | 1.000 | 1.000–1.003 |
| M4 transferable RL | family | official | 57 | 1.000 | 1.000–1.009 |
| M4 transferable RL | family | pointwise_dag | 150 | 1.000 | 1.000–1.000 |
| M4 transferable RL | family | residual_mlp | 150 | 1.000 | 1.000–1.010 |
| M4-GO | family | attention | 150 | 1.000 | 1.000–1.008 |
| M4-GO | family | fanout | 150 | 1.000 | 1.000–1.006 |
| M4-GO | family | gated_mlp | 150 | 1.000 | 1.000–1.000 |
| M4-GO | family | mixed | 150 | 1.000 | 1.000–1.001 |
| M4-GO | family | official | 57 | 1.000 | 1.000–1.014 |
| M4-GO | family | pointwise_dag | 150 | 1.000 | 1.000–1.000 |
| M4-GO | family | residual_mlp | 150 | 1.000 | 1.000–1.008 |
| M5 beam | family | attention | 50 | 1.024 | 0.973–1.088 |
| M5 beam | family | fanout | 50 | 1.010 | 0.938–1.190 |
| M5 beam | family | gated_mlp | 50 | 1.176 | 1.055–1.502 |
| M5 beam | family | mixed | 50 | 1.036 | 0.992–1.131 |
| M5 beam | family | official | 19 | 1.031 | 0.905–1.091 |
| M5 beam | family | pointwise_dag | 50 | 1.019 | 0.882–1.089 |
| M5 beam | family | residual_mlp | 50 | 1.056 | 1.000–1.114 |
| M5 + MatMul chains | family | attention | 50 | 0.991 | 0.862–1.009 |
| M5 + MatMul chains | family | fanout | 50 | 0.963 | 0.907–1.155 |
| M5 + MatMul chains | family | gated_mlp | 50 | 1.175 | 1.074–1.502 |
| M5 + MatMul chains | family | mixed | 50 | 1.000 | 0.925–1.082 |
| M5 + MatMul chains | family | official | 19 | 1.011 | 0.863–1.057 |
| M5 + MatMul chains | family | pointwise_dag | 50 | 1.019 | 0.882–1.089 |
| M5 + MatMul chains | family | residual_mlp | 50 | 1.014 | 1.000–1.039 |
| M5 original, uncapped (reference) | family | official | 19 | 1.025 | 0.955–1.103 |
| Upper bound (10x cap) | family | attention | 50 | 1.000 | 1.000–1.000 |
| Upper bound (10x cap) | family | fanout | 50 | 1.000 | 1.000–1.000 |
| Upper bound (10x cap) | family | gated_mlp | 50 | 1.000 | 1.000–1.000 |
| Upper bound (10x cap) | family | mixed | 50 | 1.000 | 1.000–1.000 |
| Upper bound (10x cap) | family | official | 19 | 1.000 | 1.000–1.000 |
| Upper bound (10x cap) | family | pointwise_dag | 50 | 1.000 | 1.000–1.000 |
| Upper bound (10x cap) | family | residual_mlp | 50 | 1.000 | 1.000–1.000 |
| M0 default | size | large | 103 | 1.056 | 1.022–1.154 |
| M0 default | size | medium | 99 | 1.176 | 1.095–1.474 |
| M0 default | size | small | 117 | 1.406 | 1.202–1.673 |
| M1 random search | size | large | 309 | 1.056 | 1.022–1.141 |
| M1 random search | size | medium | 297 | 1.124 | 1.059–1.219 |
| M1 random search | size | small | 351 | 1.057 | 1.000–1.166 |
| M2 tuned greedy | size | large | 103 | 1.000 | 1.000–1.000 |
| M2 tuned greedy | size | medium | 99 | 1.000 | 1.000–1.000 |
| M2 tuned greedy | size | small | 117 | 1.000 | 1.000–1.000 |
| M2 greedy at 1x cap | size | large | 7 | 1.020 | 1.000–1.031 |
| M2 greedy at 1x cap | size | medium | 6 | 1.061 | 1.000–1.162 |
| M2 greedy at 1x cap | size | small | 6 | 1.165 | 1.056–1.288 |
| M4 transferable RL | size | large | 309 | 1.000 | 1.000–1.003 |
| M4 transferable RL | size | medium | 297 | 1.000 | 1.000–1.006 |
| M4 transferable RL | size | small | 351 | 1.000 | 1.000–1.016 |
| M4-GO | size | large | 309 | 1.000 | 1.000–1.001 |
| M4-GO | size | medium | 297 | 1.000 | 1.000–1.007 |
| M4-GO | size | small | 351 | 1.000 | 1.000–1.013 |
| M5 beam | size | large | 103 | 1.027 | 1.003–1.076 |
| M5 beam | size | medium | 99 | 1.074 | 0.992–1.172 |
| M5 beam | size | small | 117 | 1.080 | 0.966–1.189 |
| M5 + MatMul chains | size | large | 103 | 1.017 | 0.991–1.069 |
| M5 + MatMul chains | size | medium | 99 | 1.028 | 0.903–1.165 |
| M5 + MatMul chains | size | small | 117 | 1.000 | 0.895–1.115 |
| M5 original, uncapped (reference) | size | large | 7 | 1.019 | 0.978–1.031 |
| M5 original, uncapped (reference) | size | medium | 6 | 1.152 | 1.054–1.223 |
| M5 original, uncapped (reference) | size | small | 6 | 0.977 | 0.732–1.076 |
| Upper bound (10x cap) | size | large | 103 | 1.000 | 1.000–1.000 |
| Upper bound (10x cap) | size | medium | 99 | 1.000 | 1.000–1.000 |
| Upper bound (10x cap) | size | small | 117 | 1.000 | 1.000–1.000 |
| M0 default | split | hardware | 100 | 1.186 | 1.092–1.774 |
| M0 default | split | official | 19 | 1.170 | 1.065–1.385 |
| M0 default | split | test | 100 | 1.243 | 1.078–1.488 |
| M0 default | split | transfer | 100 | 1.157 | 1.052–1.500 |
| M1 random search | split | hardware | 300 | 1.105 | 1.029–1.581 |
| M1 random search | split | official | 57 | 1.091 | 1.029–1.170 |
| M1 random search | split | test | 300 | 1.075 | 1.006–1.180 |
| M1 random search | split | transfer | 300 | 1.068 | 1.024–1.147 |
| M2 tuned greedy | split | hardware | 100 | 1.000 | 1.000–1.000 |
| M2 tuned greedy | split | official | 19 | 1.000 | 1.000–1.000 |
| M2 tuned greedy | split | test | 100 | 1.000 | 1.000–1.000 |
| M2 tuned greedy | split | transfer | 100 | 1.000 | 1.000–1.000 |
| M2 greedy at 1x cap | split | official | 19 | 1.031 | 1.000–1.103 |
| M4 transferable RL | split | hardware | 300 | 1.000 | 1.000–1.015 |
| M4 transferable RL | split | official | 57 | 1.000 | 1.000–1.009 |
| M4 transferable RL | split | test | 300 | 1.000 | 1.000–1.000 |
| M4 transferable RL | split | transfer | 300 | 1.000 | 1.000–1.006 |
| M4-GO | split | hardware | 300 | 1.000 | 1.000–1.016 |
| M4-GO | split | official | 57 | 1.000 | 1.000–1.014 |
| M4-GO | split | test | 300 | 1.000 | 1.000–1.000 |
| M4-GO | split | transfer | 300 | 1.000 | 1.000–1.001 |
| M5 beam | split | hardware | 100 | 1.069 | 1.000–1.144 |
| M5 beam | split | official | 19 | 1.031 | 0.905–1.091 |
| M5 beam | split | test | 100 | 1.087 | 0.982–1.244 |
| M5 beam | split | transfer | 100 | 1.021 | 0.951–1.086 |
| M5 + MatMul chains | split | hardware | 100 | 1.071 | 1.000–1.157 |
| M5 + MatMul chains | split | official | 19 | 1.011 | 0.863–1.057 |
| M5 + MatMul chains | split | test | 100 | 1.005 | 0.919–1.175 |
| M5 + MatMul chains | split | transfer | 100 | 1.000 | 0.878–1.028 |
| M5 original, uncapped (reference) | split | official | 19 | 1.025 | 0.955–1.103 |
| Upper bound (10x cap) | split | hardware | 100 | 1.000 | 1.000–1.000 |
| Upper bound (10x cap) | split | official | 19 | 1.000 | 1.000–1.000 |
| Upper bound (10x cap) | split | test | 100 | 1.000 | 1.000–1.000 |
| Upper bound (10x cap) | split | transfer | 100 | 1.000 | 1.000–1.000 |

## Worst graph per method

| Method | Split | Graph | Family | Ops | Pressure | Ratio |
| --- | --- | --- | --- | --- | --- | --- |
| M0 default | transfer | transfer/00085.json | pointwise_dag | 5 | 1.46 | 6.000 |
| M1 random search | test | test/00064.json | residual_mlp | 98 | 0.66 | 3.820 |
| M2 tuned greedy | official | benchmarks/mlsys-2026-2.json | official | 5 | 1.64 | 1.000 |
| M2 greedy at 1x cap | official | benchmarks/mlsys-2026-11.json | official | 26 | 3.50 | 1.338 |
| M4 transferable RL | transfer | transfer/00097.json | pointwise_dag | 4 | 5.24 | 2.395 |
| M4-GO | transfer | transfer/00097.json | pointwise_dag | 4 | 5.24 | 2.395 |
| M5 beam | test | test/00064.json | residual_mlp | 98 | 0.66 | 3.182 |
| M5 + MatMul chains | test | test/00064.json | residual_mlp | 98 | 0.66 | 2.777 |
| M5 original, uncapped (reference) | official | benchmarks/mlsys-2026-11.json | official | 26 | 3.50 | 1.328 |
| Upper bound (10x cap) | official | benchmarks/mlsys-2026-3.json | official | 4 | 2.18 | 1.000 |

## Cost and break-even

N* = offline training wall time ÷ online wall time saved per graph against the reference. "never" means the method is not faster online.

| Method | Training s | Training calls | Online ms/graph | Reference ms/graph | N* |
| --- | --- | --- | --- | --- | --- |
| M4 transferable RL | 655 | 536787 | 25.3 | 36.4 | 58523 |
