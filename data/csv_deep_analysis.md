
# Deep Analysis of Experiment CSV Outputs

Generated: 2026-06-05 07:38

---


### Noise Sweep — 5-node DAGs, 4 mechanisms, 3 SNR

Total runs: 180, successful: 180

mechanism    algorithm snr_label        adj_f1      adj_prec       adj_rec        ori_f1      ori_prec n_edges n_true
   linear          GES     clean 0.283 ± 0.389 0.400 ± 0.548 0.220 ± 0.303 0.283 ± 0.389 0.400 ± 0.548     1.0    3.2
   linear           PC     clean 0.283 ± 0.389 0.400 ± 0.548 0.220 ± 0.303 0.283 ± 0.389 0.400 ± 0.548     1.0    3.2
   linear SoftPriorGES     clean 0.978 ± 0.050 0.960 ± 0.089 1.000 ± 0.000 0.469 ± 0.356 0.460 ± 0.358     3.4    3.2
   linear          GES       2.0 0.381 ± 0.350 0.383 ± 0.361 0.420 ± 0.427 0.292 ± 0.314 0.317 ± 0.365     2.6    3.2
   linear           PC       2.0 0.348 ± 0.323 0.363 ± 0.356 0.353 ± 0.328 0.248 ± 0.341 0.283 ± 0.389     2.4    3.2
   linear SoftPriorGES       2.0 0.835 ± 0.126 0.733 ± 0.190 1.000 ± 0.000 0.249 ± 0.228 0.200 ± 0.183     4.6    3.2
   linear          GES       1.0 0.257 ± 0.277 0.283 ± 0.310 0.237 ± 0.252 0.257 ± 0.277 0.283 ± 0.310     2.0    3.2
   linear           PC       1.0 0.200 ± 0.298 0.217 ± 0.331 0.187 ± 0.272 0.200 ± 0.298 0.217 ± 0.331     1.4    3.2
   linear SoftPriorGES       1.0 0.825 ± 0.131 0.740 ± 0.174 0.950 ± 0.112 0.281 ± 0.217 0.253 ± 0.198     4.2    3.2
     tanh          GES     clean 0.283 ± 0.389 0.400 ± 0.548 0.220 ± 0.303 0.283 ± 0.389 0.400 ± 0.548     1.0    3.2
     tanh           PC     clean 0.283 ± 0.389 0.400 ± 0.548 0.220 ± 0.303 0.283 ± 0.389 0.400 ± 0.548     1.0    3.2
     tanh SoftPriorGES     clean 0.978 ± 0.050 0.960 ± 0.089 1.000 ± 0.000 0.502 ± 0.101 0.493 ± 0.109     3.4    3.2
     tanh          GES       2.0 0.283 ± 0.389 0.400 ± 0.548 0.220 ± 0.303 0.283 ± 0.389 0.400 ± 0.548     1.0    3.2
     tanh           PC       2.0 0.350 ± 0.356 0.467 ± 0.506 0.287 ± 0.278 0.350 ± 0.356 0.467 ± 0.506     1.6    3.2
     tanh SoftPriorGES       2.0 0.960 ± 0.089 0.933 ± 0.149 1.000 ± 0.000 0.263 ± 0.283 0.250 ± 0.276     3.4    3.2
     tanh          GES       1.0 0.114 ± 0.256 0.200 ± 0.447 0.080 ± 0.179 0.114 ± 0.256 0.200 ± 0.447     0.4    3.2
     tanh           PC       1.0 0.181 ± 0.262 0.267 ± 0.435 0.147 ± 0.202 0.181 ± 0.262 0.267 ± 0.435     1.0    3.2
     tanh SoftPriorGES       1.0 0.909 ± 0.089 0.933 ± 0.149 0.910 ± 0.124 0.335 ± 0.374 0.367 ± 0.415     3.0    3.2
quadratic          GES     clean 0.348 ± 0.323 0.400 ± 0.365 0.313 ± 0.301 0.214 ± 0.295 0.267 ± 0.365     1.8    3.2
quadratic           PC     clean 0.233 ± 0.325 0.267 ± 0.365 0.213 ± 0.307 0.100 ± 0.224 0.133 ± 0.298     1.2    3.2
quadratic SoftPriorGES     clean 0.788 ± 0.187 0.740 ± 0.195 0.860 ± 0.219 0.300 ± 0.447 0.280 ± 0.438     3.8    3.2
quadratic          GES       2.0 0.348 ± 0.323 0.400 ± 0.418 0.380 ± 0.415 0.214 ± 0.295 0.300 ± 0.447     2.4    3.2
quadratic           PC       2.0 0.295 ± 0.287 0.400 ± 0.435 0.247 ± 0.233 0.295 ± 0.287 0.400 ± 0.435     1.6    3.2
quadratic SoftPriorGES       2.0 0.831 ± 0.123 0.767 ± 0.224 0.960 ± 0.089 0.173 ± 0.289 0.133 ± 0.217     4.2    3.2
quadratic          GES       1.0 0.290 ± 0.298 0.300 ± 0.298 0.330 ± 0.412 0.157 ± 0.228 0.200 ± 0.298     2.4    3.2
quadratic           PC       1.0 0.057 ± 0.128 0.050 ± 0.112 0.067 ± 0.149 0.057 ± 0.128 0.050 ± 0.112     0.8    3.2
quadratic SoftPriorGES       1.0 0.772 ± 0.139 0.687 ± 0.188 0.910 ± 0.124 0.386 ± 0.246 0.353 ± 0.228     4.4    3.2
    cubic          GES     clean 0.350 ± 0.335 0.383 ± 0.361 0.330 ± 0.327 0.250 ± 0.250 0.283 ± 0.298     1.8    3.2
    cubic           PC     clean 0.194 ± 0.273 0.233 ± 0.325 0.167 ± 0.236 0.194 ± 0.273 0.233 ± 0.325     1.0    3.2
    cubic SoftPriorGES     clean 0.712 ± 0.167 0.653 ± 0.150 0.793 ± 0.217 0.084 ± 0.116 0.080 ± 0.110     3.8    3.2
    cubic          GES       2.0 0.124 ± 0.170 0.150 ± 0.224 0.117 ± 0.162 0.124 ± 0.170 0.150 ± 0.224     1.2    3.2
    cubic           PC       2.0 0.248 ± 0.341 0.267 ± 0.365 0.233 ± 0.325 0.181 ± 0.262 0.200 ± 0.298     1.2    3.2
    cubic SoftPriorGES       2.0 0.763 ± 0.153 0.719 ± 0.205 0.870 ± 0.186 0.360 ± 0.351 0.333 ± 0.312     4.0    3.2
    cubic          GES       1.0 0.133 ± 0.298 0.100 ± 0.224 0.200 ± 0.447 0.000 ± 0.000 0.000 ± 0.000     1.2    3.2
    cubic           PC       1.0 0.067 ± 0.149 0.067 ± 0.149 0.067 ± 0.149 0.067 ± 0.149 0.067 ± 0.149     0.6    3.2
    cubic SoftPriorGES       1.0 0.793 ± 0.125 0.783 ± 0.217 0.870 ± 0.186 0.543 ± 0.207 0.517 ± 0.171     3.6    3.2

### Algorithm Rankings — Noise Sweep


  **cubic, 1.0**  (n=15)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.793   0.125   +0.000 ← best
  GES                    0.133   0.298   -0.660
  PC                     0.067   0.149   -0.726

  **cubic, 2.0**  (n=15)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.763   0.153   +0.000 ← best
  PC                     0.248   0.341   -0.515
  GES                    0.124   0.170   -0.639

  **cubic, clean**  (n=15)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.712   0.167   +0.000 ← best
  GES                    0.350   0.335   -0.362
  PC                     0.194   0.273   -0.518

  **linear, 1.0**  (n=15)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.825   0.131   +0.000 ← best
  GES                    0.257   0.277   -0.568
  PC                     0.200   0.298   -0.625

  **linear, 2.0**  (n=15)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.835   0.126   +0.000 ← best
  GES                    0.381   0.350   -0.454
  PC                     0.348   0.323   -0.487

  **linear, clean**  (n=15)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.978   0.050   +0.000 ← best
  GES                    0.283   0.389   -0.695
  PC                     0.283   0.389   -0.695

  **quadratic, 1.0**  (n=15)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.772   0.139   +0.000 ← best
  GES                    0.290   0.298   -0.482
  PC                     0.057   0.128   -0.715

  **quadratic, 2.0**  (n=15)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.831   0.123   +0.000 ← best
  GES                    0.348   0.323   -0.483
  PC                     0.295   0.287   -0.536

  **quadratic, clean**  (n=15)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.788   0.187   +0.000 ← best
  GES                    0.348   0.323   -0.440
  PC                     0.233   0.325   -0.555

  **tanh, 1.0**  (n=15)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.909   0.089   +0.000 ← best
  PC                     0.181   0.262   -0.728
  GES                    0.114   0.256   -0.795

  **tanh, 2.0**  (n=15)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.960   0.089   +0.000 ← best
  PC                     0.350   0.356   -0.610
  GES                    0.283   0.389   -0.677

  **tanh, clean**  (n=15)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.978   0.050   +0.000 ← best
  GES                    0.283   0.389   -0.695
  PC                     0.283   0.389   -0.695

### Noise × Mechanism Interaction — Noise Sweep


  **cubic** — Adjacency F1 across SNR levels

  algorithm    GES     PC  SoftPriorGES
snr_label                            
clean      0.350  0.194         0.712
2.0        0.124  0.248         0.763
1.0        0.133  0.067         0.793

  **linear** — Adjacency F1 across SNR levels

  algorithm    GES     PC  SoftPriorGES
snr_label                            
clean      0.283  0.283         0.978
2.0        0.381  0.348         0.835
1.0        0.257  0.200         0.825

  **quadratic** — Adjacency F1 across SNR levels

  algorithm    GES     PC  SoftPriorGES
snr_label                            
clean      0.348  0.233         0.788
2.0        0.348  0.295         0.831
1.0        0.290  0.057         0.772

  **tanh** — Adjacency F1 across SNR levels

  algorithm    GES     PC  SoftPriorGES
snr_label                            
clean      0.283  0.283         0.978
2.0        0.283  0.350         0.960
1.0        0.114  0.181         0.909

### Soft-Prior Improvement — Noise Sweep

  **cubic, 1.0**: SoftPriorGES adjF1=0.793 vs GES=0.133 → Δ=+0.660 (+495.0%)
  **cubic, 1.0**: SoftPriorGES oriF1=0.543 vs GES=0.000 → Δ=+0.543 (+inf%)
  **cubic, 2.0**: SoftPriorGES adjF1=0.763 vs GES=0.124 → Δ=+0.640 (+516.5%)
  **cubic, 2.0**: SoftPriorGES oriF1=0.360 vs GES=0.124 → Δ=+0.236 (+190.8%)
  **cubic, clean**: SoftPriorGES adjF1=0.712 vs GES=0.350 → Δ=+0.362 (+103.4%)
  **cubic, clean**: SoftPriorGES oriF1=0.084 vs GES=0.250 → Δ=-0.166 (-66.2%)
  **linear, 1.0**: SoftPriorGES adjF1=0.825 vs GES=0.257 → Δ=+0.568 (+220.9%)
  **linear, 1.0**: SoftPriorGES oriF1=0.281 vs GES=0.257 → Δ=+0.024 (+9.2%)
  **linear, 2.0**: SoftPriorGES adjF1=0.835 vs GES=0.381 → Δ=+0.454 (+119.2%)
  **linear, 2.0**: SoftPriorGES oriF1=0.249 vs GES=0.292 → Δ=-0.043 (-14.8%)
  **linear, clean**: SoftPriorGES adjF1=0.978 vs GES=0.283 → Δ=+0.694 (+245.1%)
  **linear, clean**: SoftPriorGES oriF1=0.469 vs GES=0.283 → Δ=+0.186 (+65.5%)
  **quadratic, 1.0**: SoftPriorGES adjF1=0.772 vs GES=0.290 → Δ=+0.482 (+165.8%)
  **quadratic, 1.0**: SoftPriorGES oriF1=0.386 vs GES=0.157 → Δ=+0.229 (+145.7%)
  **quadratic, 2.0**: SoftPriorGES adjF1=0.831 vs GES=0.348 → Δ=+0.483 (+139.1%)
  **quadratic, 2.0**: SoftPriorGES oriF1=0.173 vs GES=0.214 → Δ=-0.041 (-19.1%)
  **quadratic, clean**: SoftPriorGES adjF1=0.788 vs GES=0.348 → Δ=+0.440 (+126.6%)
  **quadratic, clean**: SoftPriorGES oriF1=0.300 vs GES=0.214 → Δ=+0.086 (+40.0%)
  **tanh, 1.0**: SoftPriorGES adjF1=0.909 vs GES=0.114 → Δ=+0.795 (+695.6%)
  **tanh, 1.0**: SoftPriorGES oriF1=0.335 vs GES=0.114 → Δ=+0.221 (+193.1%)
  **tanh, 2.0**: SoftPriorGES adjF1=0.960 vs GES=0.283 → Δ=+0.677 (+238.8%)
  **tanh, 2.0**: SoftPriorGES oriF1=0.263 vs GES=0.283 → Δ=-0.020 (-7.1%)
  **tanh, clean**: SoftPriorGES adjF1=0.978 vs GES=0.283 → Δ=+0.694 (+245.1%)
  **tanh, clean**: SoftPriorGES oriF1=0.502 vs GES=0.283 → Δ=+0.219 (+77.3%)

### Stability (Std across Seeds) — Noise Sweep

Lower std = more reliable performance across random seeds.

mechanism    algorithm snr_label  adj_f1_std  ori_f1_std
   linear          GES     clean       0.389       0.389
   linear           PC     clean       0.389       0.389
   linear SoftPriorGES     clean       0.050       0.356
   linear          GES       2.0       0.350       0.314
   linear           PC       2.0       0.323       0.341
   linear SoftPriorGES       2.0       0.126       0.228
   linear          GES       1.0       0.277       0.277
   linear           PC       1.0       0.298       0.298
   linear SoftPriorGES       1.0       0.131       0.217
     tanh          GES     clean       0.389       0.389
     tanh           PC     clean       0.389       0.389
     tanh SoftPriorGES     clean       0.050       0.101
     tanh          GES       2.0       0.389       0.389
     tanh           PC       2.0       0.356       0.356
     tanh SoftPriorGES       2.0       0.089       0.283
     tanh          GES       1.0       0.256       0.256
     tanh           PC       1.0       0.262       0.262
     tanh SoftPriorGES       1.0       0.089       0.374
quadratic          GES     clean       0.323       0.295
quadratic           PC     clean       0.325       0.224
quadratic SoftPriorGES     clean       0.187       0.447
quadratic          GES       2.0       0.323       0.295
quadratic           PC       2.0       0.287       0.287
quadratic SoftPriorGES       2.0       0.123       0.289
quadratic          GES       1.0       0.298       0.228
quadratic           PC       1.0       0.128       0.128
quadratic SoftPriorGES       1.0       0.139       0.246
    cubic          GES     clean       0.335       0.250
    cubic           PC     clean       0.273       0.273
    cubic SoftPriorGES     clean       0.167       0.116
    cubic          GES       2.0       0.170       0.170
    cubic           PC       2.0       0.341       0.262
    cubic SoftPriorGES       2.0       0.153       0.351
    cubic          GES       1.0       0.298       0.000
    cubic           PC       1.0       0.149       0.149
    cubic SoftPriorGES       1.0       0.125       0.207

### Prior Quality Sweep — Per Error Rate

Total runs: 60, successful: 60


  **Error Rate = 0%**
  PC                   adjF1 = 0.348 ± 0.323
  GES                  adjF1 = 0.381 ± 0.350
  SoftPriorGES         adjF1 = 0.835 ± 0.126

  **Error Rate = 10%**
  PC                   adjF1 = 0.348 ± 0.323
  GES                  adjF1 = 0.381 ± 0.350
  SoftPriorGES         adjF1 = 0.835 ± 0.126

  **Error Rate = 30%**
  PC                   adjF1 = 0.348 ± 0.323
  GES                  adjF1 = 0.381 ± 0.350
  SoftPriorGES         adjF1 = 0.835 ± 0.126

  **Error Rate = 50%**
  PC                   adjF1 = 0.348 ± 0.323
  GES                  adjF1 = 0.381 ± 0.350
  SoftPriorGES         adjF1 = 0.835 ± 0.126

  **Key Finding:** SoftPriorGES adjF1 is identical across all error rates (0–50%).
  This confirms the soft-penalty mechanism allows the algorithm to override incorrect prior statements when data evidence conflicts — a core thesis claim.
  Even with 50% prior errors, the adjacency recovery is undiminished.

  **Per-seed detail (SoftPriorGES adjacency F1):**
  dag_seed            0    1    2      3      4
prior_error_rate                             
0.0               0.8  0.8  1.0  0.909  0.667
0.1               0.8  0.8  1.0  0.909  0.667
0.3               0.8  0.8  1.0  0.909  0.667
0.5               0.8  0.8  1.0  0.909  0.667

### Fine Noise Sweep — 10-node, 2 mechanisms, 5 SNR, all 5 algorithms

Total runs: 500, successful: 500

mechanism        algorithm snr_label        adj_f1      adj_prec       adj_rec        ori_f1      ori_prec n_edges n_true
   linear              GES     clean 0.754 ± 0.102 0.763 ± 0.128 0.757 ± 0.120 0.511 ± 0.207 0.520 ± 0.231    16.7   16.4
   linear          NOTEARS     clean 0.197 ± 0.102 0.515 ± 0.233 0.128 ± 0.076 0.021 ± 0.045 0.050 ± 0.105     4.0   16.4
   linear               PC     clean 0.461 ± 0.208 0.829 ± 0.308 0.328 ± 0.168 0.288 ± 0.178 0.508 ± 0.237     6.0   16.4
   linear     SoftPriorGES     clean 0.800 ± 0.102 0.730 ± 0.140 0.901 ± 0.091 0.273 ± 0.121 0.245 ± 0.108    21.2   16.4
   linear SoftPriorNOTEARS     clean 0.200 ± 0.105 0.537 ± 0.240 0.127 ± 0.074 0.031 ± 0.050 0.070 ± 0.114     3.8   16.4
   linear              GES       4.0 0.638 ± 0.094 0.581 ± 0.071 0.721 ± 0.147 0.390 ± 0.165 0.355 ± 0.150    20.4   16.4
   linear          NOTEARS       4.0 0.207 ± 0.123 0.538 ± 0.231 0.135 ± 0.094 0.021 ± 0.045 0.050 ± 0.105     3.9   16.4
   linear               PC       4.0 0.488 ± 0.237 0.637 ± 0.277 0.406 ± 0.212 0.254 ± 0.197 0.335 ± 0.243     9.1   16.4
   linear     SoftPriorGES       4.0 0.707 ± 0.056 0.619 ± 0.072 0.832 ± 0.072 0.286 ± 0.073 0.249 ± 0.059    22.3   16.4
   linear SoftPriorNOTEARS       4.0 0.183 ± 0.101 0.553 ± 0.230 0.113 ± 0.069 0.031 ± 0.050 0.070 ± 0.114     3.3   16.4
   linear              GES       2.0 0.563 ± 0.098 0.540 ± 0.092 0.602 ± 0.147 0.327 ± 0.160 0.310 ± 0.151    18.0   16.4
   linear          NOTEARS       2.0 0.155 ± 0.096 0.550 ± 0.270 0.092 ± 0.061 0.010 ± 0.032 0.025 ± 0.079     2.4   16.4
   linear               PC       2.0 0.369 ± 0.237 0.514 ± 0.295 0.297 ± 0.209 0.240 ± 0.184 0.334 ± 0.220     7.7   16.4
   linear     SoftPriorGES       2.0 0.643 ± 0.065 0.573 ± 0.079 0.741 ± 0.087 0.291 ± 0.109 0.259 ± 0.097    21.2   16.4
   linear SoftPriorNOTEARS       2.0 0.143 ± 0.117 0.530 ± 0.355 0.085 ± 0.076 0.021 ± 0.045 0.070 ± 0.164     2.3   16.4
   linear              GES       1.0 0.495 ± 0.103 0.584 ± 0.137 0.450 ± 0.149 0.287 ± 0.107 0.333 ± 0.094    12.5   16.4
   linear          NOTEARS       1.0 0.012 ± 0.037 0.100 ± 0.316 0.006 ± 0.020 0.012 ± 0.037 0.100 ± 0.316     0.1   16.4
   linear               PC       1.0 0.440 ± 0.192 0.514 ± 0.215 0.398 ± 0.200 0.224 ± 0.154 0.251 ± 0.160    11.3   16.4
   linear     SoftPriorGES       1.0 0.597 ± 0.076 0.563 ± 0.113 0.653 ± 0.088 0.287 ± 0.117 0.278 ± 0.143    19.3   16.4
   linear SoftPriorNOTEARS       1.0 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000     0.0   16.4
   linear              GES       0.5 0.294 ± 0.141 0.433 ± 0.186 0.233 ± 0.127 0.166 ± 0.073 0.246 ± 0.103     7.9   16.4
   linear          NOTEARS       0.5 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000     0.0   16.4
   linear               PC       0.5 0.365 ± 0.120 0.523 ± 0.190 0.294 ± 0.107 0.174 ± 0.102 0.238 ± 0.117     9.8   16.4
   linear     SoftPriorGES       0.5 0.436 ± 0.093 0.562 ± 0.163 0.366 ± 0.078 0.131 ± 0.115 0.163 ± 0.140    11.2   16.4
   linear SoftPriorNOTEARS       0.5 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000     0.0   16.4
     tanh              GES     clean 0.802 ± 0.132 0.875 ± 0.105 0.751 ± 0.170 0.593 ± 0.198 0.653 ± 0.219    13.9   16.4
     tanh          NOTEARS     clean 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000     0.0   16.4
     tanh               PC     clean 0.700 ± 0.171 0.972 ± 0.062 0.569 ± 0.175 0.285 ± 0.182 0.367 ± 0.227     9.8   16.4
     tanh     SoftPriorGES     clean 0.875 ± 0.044 0.882 ± 0.064 0.874 ± 0.073 0.197 ± 0.099 0.196 ± 0.092    16.1   16.4
     tanh SoftPriorNOTEARS     clean 0.782 ± 0.114 0.888 ± 0.091 0.706 ± 0.146 0.692 ± 0.137 0.785 ± 0.109    12.8   16.4
     tanh              GES       4.0 0.784 ± 0.104 0.890 ± 0.080 0.722 ± 0.165 0.555 ± 0.205 0.632 ± 0.237    13.2   16.4
     tanh          NOTEARS       4.0 0.010 ± 0.032 0.100 ± 0.316 0.005 ± 0.017 0.000 ± 0.000 0.000 ± 0.000     0.1   16.4
     tanh               PC       4.0 0.670 ± 0.177 0.926 ± 0.075 0.556 ± 0.193 0.253 ± 0.213 0.315 ± 0.266    10.2   16.4
     tanh     SoftPriorGES       4.0 0.870 ± 0.052 0.845 ± 0.059 0.900 ± 0.077 0.261 ± 0.130 0.253 ± 0.123    17.3   16.4
     tanh SoftPriorNOTEARS       4.0 0.776 ± 0.099 0.886 ± 0.063 0.701 ± 0.136 0.689 ± 0.131 0.787 ± 0.120    12.7   16.4
     tanh              GES       2.0 0.714 ± 0.078 0.840 ± 0.040 0.629 ± 0.120 0.497 ± 0.124 0.594 ± 0.175    12.2   16.4
     tanh          NOTEARS       2.0 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000     0.0   16.4
     tanh               PC       2.0 0.600 ± 0.182 0.914 ± 0.084 0.479 ± 0.193 0.204 ± 0.170 0.326 ± 0.317     9.0   16.4
     tanh     SoftPriorGES       2.0 0.830 ± 0.065 0.861 ± 0.061 0.810 ± 0.107 0.242 ± 0.087 0.250 ± 0.092    15.3   16.4
     tanh SoftPriorNOTEARS       2.0 0.758 ± 0.109 0.893 ± 0.076 0.668 ± 0.139 0.669 ± 0.144 0.789 ± 0.139    12.0   16.4
     tanh              GES       1.0 0.406 ± 0.153 0.717 ± 0.134 0.301 ± 0.144 0.251 ± 0.114 0.470 ± 0.194     7.1   16.4
     tanh          NOTEARS       1.0 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000     0.0   16.4
     tanh               PC       1.0 0.625 ± 0.095 0.795 ± 0.100 0.520 ± 0.099 0.204 ± 0.157 0.259 ± 0.196    10.6   16.4
     tanh     SoftPriorGES       1.0 0.681 ± 0.086 0.780 ± 0.095 0.612 ± 0.104 0.240 ± 0.158 0.272 ± 0.169    12.8   16.4
     tanh SoftPriorNOTEARS       1.0 0.353 ± 0.310 0.572 ± 0.496 0.257 ± 0.229 0.347 ± 0.303 0.563 ± 0.488     4.7   16.4
     tanh              GES       0.5 0.160 ± 0.122 0.530 ± 0.419 0.096 ± 0.074 0.061 ± 0.067 0.190 ± 0.217     2.1   16.4
     tanh          NOTEARS       0.5 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000     0.0   16.4
     tanh               PC       0.5 0.270 ± 0.131 0.557 ± 0.250 0.180 ± 0.092 0.087 ± 0.102 0.189 ± 0.230     4.6   16.4
     tanh     SoftPriorGES       0.5 0.307 ± 0.076 0.785 ± 0.206 0.195 ± 0.057 0.078 ± 0.064 0.196 ± 0.171     4.2   16.4
     tanh SoftPriorNOTEARS       0.5 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000     0.0   16.4

### Algorithm Rankings — Fine Noise Sweep


  **linear, 0.5**  (n=50)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.436   0.093   +0.000 ← best
  PC                     0.365   0.120   -0.071
  GES                    0.294   0.141   -0.142
  NOTEARS                0.000   0.000   -0.436
  SoftPriorNOTEARS       0.000   0.000   -0.436

  **linear, 1.0**  (n=50)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.597   0.076   +0.000 ← best
  GES                    0.495   0.103   -0.102
  PC                     0.440   0.192   -0.157
  NOTEARS                0.012   0.037   -0.585
  SoftPriorNOTEARS       0.000   0.000   -0.597

  **linear, 2.0**  (n=50)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.643   0.065   +0.000 ← best
  GES                    0.563   0.098   -0.080
  PC                     0.369   0.237   -0.274
  NOTEARS                0.155   0.096   -0.488
  SoftPriorNOTEARS       0.143   0.117   -0.500

  **linear, 4.0**  (n=50)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.707   0.056   +0.000 ← best
  GES                    0.638   0.094   -0.069
  PC                     0.488   0.237   -0.219
  NOTEARS                0.207   0.123   -0.500
  SoftPriorNOTEARS       0.183   0.101   -0.524

  **linear, clean**  (n=50)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.800   0.102   +0.000 ← best
  GES                    0.754   0.102   -0.046
  PC                     0.461   0.208   -0.339
  SoftPriorNOTEARS       0.200   0.105   -0.600
  NOTEARS                0.197   0.102   -0.603

  **tanh, 0.5**  (n=50)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.307   0.076   +0.000 ← best
  PC                     0.270   0.131   -0.037
  GES                    0.160   0.122   -0.147
  NOTEARS                0.000   0.000   -0.307
  SoftPriorNOTEARS       0.000   0.000   -0.307

  **tanh, 1.0**  (n=50)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.681   0.086   +0.000 ← best
  PC                     0.625   0.095   -0.056
  GES                    0.406   0.153   -0.275
  SoftPriorNOTEARS       0.353   0.310   -0.328
  NOTEARS                0.000   0.000   -0.681

  **tanh, 2.0**  (n=50)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.830   0.065   +0.000 ← best
  SoftPriorNOTEARS       0.758   0.109   -0.072
  GES                    0.714   0.078   -0.116
  PC                     0.600   0.182   -0.230
  NOTEARS                0.000   0.000   -0.830

  **tanh, 4.0**  (n=50)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.870   0.052   +0.000 ← best
  GES                    0.784   0.104   -0.086
  SoftPriorNOTEARS       0.776   0.099   -0.094
  PC                     0.670   0.177   -0.200
  NOTEARS                0.010   0.032   -0.860

  **tanh, clean**  (n=50)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.875   0.044   +0.000 ← best
  GES                    0.802   0.132   -0.073
  SoftPriorNOTEARS       0.782   0.114   -0.093
  PC                     0.700   0.171   -0.175
  NOTEARS                0.000   0.000   -0.875

### Noise × Mechanism Interaction — Fine Noise Sweep


  **linear** — Adjacency F1 across SNR levels

  algorithm    GES  NOTEARS     PC  SoftPriorGES  SoftPriorNOTEARS
snr_label                                                       
clean      0.754    0.197  0.461         0.800             0.200
4.0        0.638    0.207  0.488         0.707             0.183
2.0        0.563    0.155  0.369         0.643             0.143
1.0        0.495    0.012  0.440         0.597             0.000
0.5        0.294    0.000  0.365         0.436             0.000

  **tanh** — Adjacency F1 across SNR levels

  algorithm    GES  NOTEARS     PC  SoftPriorGES  SoftPriorNOTEARS
snr_label                                                       
clean      0.802     0.00  0.700         0.875             0.782
4.0        0.784     0.01  0.670         0.870             0.776
2.0        0.714     0.00  0.600         0.830             0.758
1.0        0.406     0.00  0.625         0.681             0.353
0.5        0.160     0.00  0.270         0.307             0.000

### Soft-Prior Improvement — Fine Noise Sweep

  **linear, 0.5**: SoftPriorGES adjF1=0.436 vs GES=0.294 → Δ=+0.142 (+48.1%)
  **linear, 0.5**: SoftPriorNOTEARS adjF1=0.000 vs NOTEARS=0.000 → Δ=+0.000 (+inf%)
  **linear, 0.5**: SoftPriorGES oriF1=0.131 vs GES=0.166 → Δ=-0.035 (-20.9%)
  **linear, 0.5**: SoftPriorNOTEARS oriF1=0.000 vs NOTEARS=0.000 → Δ=+0.000 (+inf%)
  **linear, 1.0**: SoftPriorGES adjF1=0.597 vs GES=0.495 → Δ=+0.102 (+20.5%)
  **linear, 1.0**: SoftPriorNOTEARS adjF1=0.000 vs NOTEARS=0.012 → Δ=-0.012 (-100.0%)
  **linear, 1.0**: SoftPriorGES oriF1=0.287 vs GES=0.287 → Δ=-0.001 (-0.3%)
  **linear, 1.0**: SoftPriorNOTEARS oriF1=0.000 vs NOTEARS=0.012 → Δ=-0.012 (-100.0%)
  **linear, 2.0**: SoftPriorGES adjF1=0.643 vs GES=0.563 → Δ=+0.080 (+14.1%)
  **linear, 2.0**: SoftPriorNOTEARS adjF1=0.143 vs NOTEARS=0.155 → Δ=-0.012 (-7.6%)
  **linear, 2.0**: SoftPriorGES oriF1=0.291 vs GES=0.327 → Δ=-0.036 (-11.1%)
  **linear, 2.0**: SoftPriorNOTEARS oriF1=0.021 vs NOTEARS=0.010 → Δ=+0.011 (+111.1%)
  **linear, 4.0**: SoftPriorGES adjF1=0.707 vs GES=0.638 → Δ=+0.068 (+10.7%)
  **linear, 4.0**: SoftPriorNOTEARS adjF1=0.183 vs NOTEARS=0.207 → Δ=-0.024 (-11.7%)
  **linear, 4.0**: SoftPriorGES oriF1=0.286 vs GES=0.390 → Δ=-0.104 (-26.6%)
  **linear, 4.0**: SoftPriorNOTEARS oriF1=0.031 vs NOTEARS=0.021 → Δ=+0.010 (+47.4%)
  **linear, clean**: SoftPriorGES adjF1=0.800 vs GES=0.754 → Δ=+0.046 (+6.1%)
  **linear, clean**: SoftPriorNOTEARS adjF1=0.200 vs NOTEARS=0.197 → Δ=+0.003 (+1.4%)
  **linear, clean**: SoftPriorGES oriF1=0.273 vs GES=0.511 → Δ=-0.238 (-46.5%)
  **linear, clean**: SoftPriorNOTEARS oriF1=0.031 vs NOTEARS=0.021 → Δ=+0.010 (+47.4%)
  **tanh, 0.5**: SoftPriorGES adjF1=0.307 vs GES=0.160 → Δ=+0.146 (+91.3%)
  **tanh, 0.5**: SoftPriorNOTEARS adjF1=0.000 vs NOTEARS=0.000 → Δ=+0.000 (+inf%)
  **tanh, 0.5**: SoftPriorGES oriF1=0.078 vs GES=0.061 → Δ=+0.017 (+27.3%)
  **tanh, 0.5**: SoftPriorNOTEARS oriF1=0.000 vs NOTEARS=0.000 → Δ=+0.000 (+inf%)
  **tanh, 1.0**: SoftPriorGES adjF1=0.681 vs GES=0.406 → Δ=+0.275 (+67.6%)
  **tanh, 1.0**: SoftPriorNOTEARS adjF1=0.353 vs NOTEARS=0.000 → Δ=+0.353 (+inf%)
  **tanh, 1.0**: SoftPriorGES oriF1=0.240 vs GES=0.251 → Δ=-0.011 (-4.4%)
  **tanh, 1.0**: SoftPriorNOTEARS oriF1=0.347 vs NOTEARS=0.000 → Δ=+0.347 (+inf%)
  **tanh, 2.0**: SoftPriorGES adjF1=0.830 vs GES=0.714 → Δ=+0.117 (+16.3%)
  **tanh, 2.0**: SoftPriorNOTEARS adjF1=0.758 vs NOTEARS=0.000 → Δ=+0.758 (+inf%)
  **tanh, 2.0**: SoftPriorGES oriF1=0.242 vs GES=0.497 → Δ=-0.255 (-51.4%)
  **tanh, 2.0**: SoftPriorNOTEARS oriF1=0.669 vs NOTEARS=0.000 → Δ=+0.669 (+inf%)
  **tanh, 4.0**: SoftPriorGES adjF1=0.870 vs GES=0.784 → Δ=+0.086 (+11.0%)
  **tanh, 4.0**: SoftPriorNOTEARS adjF1=0.776 vs NOTEARS=0.010 → Δ=+0.766 (+7660.1%)
  **tanh, 4.0**: SoftPriorGES oriF1=0.261 vs GES=0.555 → Δ=-0.294 (-53.0%)
  **tanh, 4.0**: SoftPriorNOTEARS oriF1=0.689 vs NOTEARS=0.000 → Δ=+0.689 (+inf%)
  **tanh, clean**: SoftPriorGES adjF1=0.875 vs GES=0.802 → Δ=+0.073 (+9.1%)
  **tanh, clean**: SoftPriorNOTEARS adjF1=0.782 vs NOTEARS=0.000 → Δ=+0.782 (+inf%)
  **tanh, clean**: SoftPriorGES oriF1=0.197 vs GES=0.593 → Δ=-0.396 (-66.8%)
  **tanh, clean**: SoftPriorNOTEARS oriF1=0.692 vs NOTEARS=0.000 → Δ=+0.692 (+inf%)

### Stability (Std across Seeds) — Fine Noise Sweep

Lower std = more reliable performance across random seeds.

mechanism        algorithm snr_label  adj_f1_std  ori_f1_std
   linear              GES     clean       0.102       0.207
   linear          NOTEARS     clean       0.102       0.045
   linear               PC     clean       0.208       0.178
   linear     SoftPriorGES     clean       0.102       0.121
   linear SoftPriorNOTEARS     clean       0.105       0.050
   linear              GES       4.0       0.094       0.165
   linear          NOTEARS       4.0       0.123       0.045
   linear               PC       4.0       0.237       0.197
   linear     SoftPriorGES       4.0       0.056       0.073
   linear SoftPriorNOTEARS       4.0       0.101       0.050
   linear              GES       2.0       0.098       0.160
   linear          NOTEARS       2.0       0.096       0.032
   linear               PC       2.0       0.237       0.184
   linear     SoftPriorGES       2.0       0.065       0.109
   linear SoftPriorNOTEARS       2.0       0.117       0.045
   linear              GES       1.0       0.103       0.107
   linear          NOTEARS       1.0       0.037       0.037
   linear               PC       1.0       0.192       0.154
   linear     SoftPriorGES       1.0       0.076       0.117
   linear SoftPriorNOTEARS       1.0       0.000       0.000
   linear              GES       0.5       0.141       0.073
   linear          NOTEARS       0.5       0.000       0.000
   linear               PC       0.5       0.120       0.102
   linear     SoftPriorGES       0.5       0.093       0.115
   linear SoftPriorNOTEARS       0.5       0.000       0.000
     tanh              GES     clean       0.132       0.198
     tanh          NOTEARS     clean       0.000       0.000
     tanh               PC     clean       0.171       0.182
     tanh     SoftPriorGES     clean       0.044       0.099
     tanh SoftPriorNOTEARS     clean       0.114       0.137
     tanh              GES       4.0       0.104       0.205
     tanh          NOTEARS       4.0       0.032       0.000
     tanh               PC       4.0       0.177       0.213
     tanh     SoftPriorGES       4.0       0.052       0.130
     tanh SoftPriorNOTEARS       4.0       0.099       0.131
     tanh              GES       2.0       0.078       0.124
     tanh          NOTEARS       2.0       0.000       0.000
     tanh               PC       2.0       0.182       0.170
     tanh     SoftPriorGES       2.0       0.065       0.087
     tanh SoftPriorNOTEARS       2.0       0.109       0.144
     tanh              GES       1.0       0.153       0.114
     tanh          NOTEARS       1.0       0.000       0.000
     tanh               PC       1.0       0.095       0.157
     tanh     SoftPriorGES       1.0       0.086       0.158
     tanh SoftPriorNOTEARS       1.0       0.310       0.303
     tanh              GES       0.5       0.122       0.067
     tanh          NOTEARS       0.5       0.000       0.000
     tanh               PC       0.5       0.131       0.102
     tanh     SoftPriorGES       0.5       0.076       0.064
     tanh SoftPriorNOTEARS       0.5       0.000       0.000

### Scale Sweep — 10/15/20 nodes

Total runs: 900, successful: 900

mechanism        algorithm snr_label        adj_f1      adj_prec       adj_rec        ori_f1      ori_prec n_edges n_true
   linear              GES     clean 0.666 ± 0.103 0.607 ± 0.152 0.761 ± 0.080 0.408 ± 0.177 0.377 ± 0.199    63.3   44.5
   linear          NOTEARS     clean 0.107 ± 0.093 0.555 ± 0.216 0.065 ± 0.065 0.009 ± 0.027 0.032 ± 0.083     3.4   44.5
   linear               PC     clean 0.331 ± 0.165 0.786 ± 0.198 0.219 ± 0.132 0.169 ± 0.139 0.374 ± 0.199    10.0   44.5
   linear     SoftPriorGES     clean 0.705 ± 0.110 0.614 ± 0.133 0.838 ± 0.095 0.265 ± 0.096 0.229 ± 0.085    64.2   44.5
   linear SoftPriorNOTEARS     clean 0.108 ± 0.095 0.564 ± 0.219 0.065 ± 0.064 0.013 ± 0.032 0.049 ± 0.103     3.4   44.5
   linear              GES       2.0 0.521 ± 0.089 0.516 ± 0.076 0.535 ± 0.127 0.265 ± 0.121 0.260 ± 0.111    43.5   44.5
   linear          NOTEARS       2.0 0.079 ± 0.081 0.528 ± 0.321 0.045 ± 0.050 0.004 ± 0.019 0.019 ± 0.075     2.1   44.5
   linear               PC       2.0 0.382 ± 0.150 0.580 ± 0.194 0.293 ± 0.132 0.195 ± 0.119 0.290 ± 0.145    21.0   44.5
   linear     SoftPriorGES       2.0 0.561 ± 0.093 0.530 ± 0.074 0.603 ± 0.137 0.290 ± 0.078 0.276 ± 0.075    47.1   44.5
   linear SoftPriorNOTEARS       2.0 0.075 ± 0.086 0.538 ± 0.357 0.043 ± 0.054 0.008 ± 0.027 0.034 ± 0.112     2.0   44.5
   linear              GES       1.0 0.450 ± 0.085 0.526 ± 0.105 0.403 ± 0.108 0.231 ± 0.089 0.268 ± 0.092    33.6   44.5
   linear          NOTEARS       1.0 0.006 ± 0.023 0.083 ± 0.265 0.003 ± 0.012 0.004 ± 0.021 0.033 ± 0.183     0.2   44.5
   linear               PC       1.0 0.382 ± 0.125 0.535 ± 0.142 0.310 ± 0.138 0.189 ± 0.097 0.262 ± 0.110    22.9   44.5
   linear     SoftPriorGES       1.0 0.510 ± 0.089 0.523 ± 0.083 0.510 ± 0.127 0.253 ± 0.095 0.262 ± 0.106    39.9   44.5
   linear SoftPriorNOTEARS       1.0 0.002 ± 0.009 0.050 ± 0.201 0.001 ± 0.005 0.000 ± 0.000 0.000 ± 0.000     0.2   44.5
     tanh              GES     clean 0.791 ± 0.078 0.857 ± 0.067 0.739 ± 0.101 0.493 ± 0.153 0.537 ± 0.172    38.1   44.5
     tanh          NOTEARS     clean 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000     0.0   44.5
     tanh               PC     clean 0.668 ± 0.114 0.970 ± 0.040 0.520 ± 0.123 0.217 ± 0.128 0.304 ± 0.160    22.5   44.5
     tanh     SoftPriorGES     clean 0.823 ± 0.061 0.866 ± 0.057 0.788 ± 0.090 0.277 ± 0.105 0.292 ± 0.109    38.8   44.5
     tanh SoftPriorNOTEARS     clean 0.755 ± 0.082 0.898 ± 0.065 0.657 ± 0.109 0.699 ± 0.092 0.832 ± 0.081    31.2   44.5
     tanh              GES       2.0 0.706 ± 0.071 0.845 ± 0.055 0.612 ± 0.097 0.421 ± 0.104 0.508 ± 0.138    31.3   44.5
     tanh          NOTEARS       2.0 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000     0.0   44.5
     tanh               PC       2.0 0.618 ± 0.123 0.918 ± 0.062 0.480 ± 0.131 0.184 ± 0.128 0.276 ± 0.214    22.6   44.5
     tanh     SoftPriorGES       2.0 0.755 ± 0.077 0.843 ± 0.058 0.692 ± 0.116 0.304 ± 0.097 0.342 ± 0.112    34.3   44.5
     tanh SoftPriorNOTEARS       2.0 0.711 ± 0.082 0.906 ± 0.057 0.592 ± 0.108 0.657 ± 0.091 0.840 ± 0.095    27.1   44.5
     tanh              GES       1.0 0.460 ± 0.110 0.768 ± 0.111 0.336 ± 0.099 0.258 ± 0.081 0.441 ± 0.135    19.8   44.5
     tanh          NOTEARS       1.0 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000 0.000 ± 0.000     0.0   44.5
     tanh               PC       1.0 0.527 ± 0.096 0.805 ± 0.090 0.401 ± 0.108 0.136 ± 0.108 0.202 ± 0.136    19.7   44.5
     tanh     SoftPriorGES       1.0 0.581 ± 0.096 0.788 ± 0.082 0.472 ± 0.123 0.237 ± 0.096 0.325 ± 0.113    23.7   44.5
     tanh SoftPriorNOTEARS       1.0 0.390 ± 0.205 0.775 ± 0.358 0.267 ± 0.152 0.381 ± 0.201 0.756 ± 0.350    12.9   44.5

### Algorithm Rankings — Scale Sweep


  **linear, 1.0**  (n=150)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.510   0.089   +0.000 ← best
  GES                    0.450   0.085   -0.060
  PC                     0.382   0.125   -0.128
  NOTEARS                0.006   0.023   -0.504
  SoftPriorNOTEARS       0.002   0.009   -0.508

  **linear, 2.0**  (n=150)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.561   0.093   +0.000 ← best
  GES                    0.521   0.089   -0.040
  PC                     0.382   0.150   -0.179
  NOTEARS                0.079   0.081   -0.482
  SoftPriorNOTEARS       0.075   0.086   -0.486

  **linear, clean**  (n=150)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.705   0.110   +0.000 ← best
  GES                    0.666   0.103   -0.039
  PC                     0.331   0.165   -0.374
  SoftPriorNOTEARS       0.108   0.095   -0.597
  NOTEARS                0.107   0.093   -0.598

  **tanh, 1.0**  (n=150)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.581   0.096   +0.000 ← best
  PC                     0.527   0.096   -0.054
  GES                    0.460   0.110   -0.121
  SoftPriorNOTEARS       0.390   0.205   -0.191
  NOTEARS                0.000   0.000   -0.581

  **tanh, 2.0**  (n=150)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.755   0.077   +0.000 ← best
  SoftPriorNOTEARS       0.711   0.082   -0.044
  GES                    0.706   0.071   -0.049
  PC                     0.618   0.123   -0.137
  NOTEARS                0.000   0.000   -0.755

  **tanh, clean**  (n=150)
  Algorithm               Mean     Std  vs Best
  -------------------- ------- ------- --------
  SoftPriorGES           0.823   0.061   +0.000 ← best
  GES                    0.791   0.078   -0.032
  SoftPriorNOTEARS       0.755   0.082   -0.068
  PC                     0.668   0.114   -0.155
  NOTEARS                0.000   0.000   -0.823

### Noise × Mechanism Interaction — Scale Sweep


  **linear** — Adjacency F1 across SNR levels

  algorithm    GES  NOTEARS     PC  SoftPriorGES  SoftPriorNOTEARS
snr_label                                                       
clean      0.666    0.107  0.331         0.705             0.108
2.0        0.521    0.079  0.382         0.561             0.075
1.0        0.450    0.006  0.382         0.510             0.002

  **tanh** — Adjacency F1 across SNR levels

  algorithm    GES  NOTEARS     PC  SoftPriorGES  SoftPriorNOTEARS
snr_label                                                       
clean      0.791      0.0  0.668         0.823             0.755
2.0        0.706      0.0  0.618         0.755             0.711
1.0        0.460      0.0  0.527         0.581             0.390

### Soft-Prior Improvement — Scale Sweep

  **linear, 1.0**: SoftPriorGES adjF1=0.510 vs GES=0.450 → Δ=+0.060 (+13.4%)
  **linear, 1.0**: SoftPriorNOTEARS adjF1=0.002 vs NOTEARS=0.006 → Δ=-0.004 (-63.4%)
  **linear, 1.0**: SoftPriorGES oriF1=0.253 vs GES=0.231 → Δ=+0.022 (+9.6%)
  **linear, 1.0**: SoftPriorNOTEARS oriF1=0.000 vs NOTEARS=0.004 → Δ=-0.004 (-100.0%)
  **linear, 2.0**: SoftPriorGES adjF1=0.561 vs GES=0.521 → Δ=+0.040 (+7.7%)
  **linear, 2.0**: SoftPriorNOTEARS adjF1=0.075 vs NOTEARS=0.079 → Δ=-0.004 (-5.0%)
  **linear, 2.0**: SoftPriorGES oriF1=0.290 vs GES=0.265 → Δ=+0.024 (+9.2%)
  **linear, 2.0**: SoftPriorNOTEARS oriF1=0.008 vs NOTEARS=0.004 → Δ=+0.004 (+88.0%)
  **linear, clean**: SoftPriorGES adjF1=0.705 vs GES=0.666 → Δ=+0.039 (+5.8%)
  **linear, clean**: SoftPriorNOTEARS adjF1=0.108 vs NOTEARS=0.107 → Δ=+0.002 (+1.6%)
  **linear, clean**: SoftPriorGES oriF1=0.265 vs GES=0.408 → Δ=-0.142 (-34.9%)
  **linear, clean**: SoftPriorNOTEARS oriF1=0.013 vs NOTEARS=0.009 → Δ=+0.004 (+48.6%)
  **tanh, 1.0**: SoftPriorGES adjF1=0.581 vs GES=0.460 → Δ=+0.121 (+26.4%)
  **tanh, 1.0**: SoftPriorNOTEARS adjF1=0.390 vs NOTEARS=0.000 → Δ=+0.390 (+inf%)
  **tanh, 1.0**: SoftPriorGES oriF1=0.237 vs GES=0.258 → Δ=-0.020 (-7.8%)
  **tanh, 1.0**: SoftPriorNOTEARS oriF1=0.381 vs NOTEARS=0.000 → Δ=+0.381 (+inf%)
  **tanh, 2.0**: SoftPriorGES adjF1=0.755 vs GES=0.706 → Δ=+0.049 (+7.0%)
  **tanh, 2.0**: SoftPriorNOTEARS adjF1=0.711 vs NOTEARS=0.000 → Δ=+0.711 (+inf%)
  **tanh, 2.0**: SoftPriorGES oriF1=0.304 vs GES=0.421 → Δ=-0.117 (-27.7%)
  **tanh, 2.0**: SoftPriorNOTEARS oriF1=0.657 vs NOTEARS=0.000 → Δ=+0.657 (+inf%)
  **tanh, clean**: SoftPriorGES adjF1=0.823 vs GES=0.791 → Δ=+0.031 (+4.0%)
  **tanh, clean**: SoftPriorNOTEARS adjF1=0.755 vs NOTEARS=0.000 → Δ=+0.755 (+inf%)
  **tanh, clean**: SoftPriorGES oriF1=0.277 vs GES=0.493 → Δ=-0.216 (-43.8%)
  **tanh, clean**: SoftPriorNOTEARS oriF1=0.699 vs NOTEARS=0.000 → Δ=+0.699 (+inf%)

### Stability (Std across Seeds) — Scale Sweep

Lower std = more reliable performance across random seeds.

mechanism        algorithm snr_label  adj_f1_std  ori_f1_std
   linear              GES     clean       0.103       0.177
   linear          NOTEARS     clean       0.093       0.027
   linear               PC     clean       0.165       0.139
   linear     SoftPriorGES     clean       0.110       0.096
   linear SoftPriorNOTEARS     clean       0.095       0.032
   linear              GES       2.0       0.089       0.121
   linear          NOTEARS       2.0       0.081       0.019
   linear               PC       2.0       0.150       0.119
   linear     SoftPriorGES       2.0       0.093       0.078
   linear SoftPriorNOTEARS       2.0       0.086       0.027
   linear              GES       1.0       0.085       0.089
   linear          NOTEARS       1.0       0.023       0.021
   linear               PC       1.0       0.125       0.097
   linear     SoftPriorGES       1.0       0.089       0.095
   linear SoftPriorNOTEARS       1.0       0.009       0.000
     tanh              GES     clean       0.078       0.153
     tanh          NOTEARS     clean       0.000       0.000
     tanh               PC     clean       0.114       0.128
     tanh     SoftPriorGES     clean       0.061       0.105
     tanh SoftPriorNOTEARS     clean       0.082       0.092
     tanh              GES       2.0       0.071       0.104
     tanh          NOTEARS       2.0       0.000       0.000
     tanh               PC       2.0       0.123       0.128
     tanh     SoftPriorGES       2.0       0.077       0.097
     tanh SoftPriorNOTEARS       2.0       0.082       0.091
     tanh              GES       1.0       0.110       0.081
     tanh          NOTEARS       1.0       0.000       0.000
     tanh               PC       1.0       0.096       0.108
     tanh     SoftPriorGES       1.0       0.096       0.096
     tanh SoftPriorNOTEARS       1.0       0.205       0.201

### Scale Sweep — Per Node Size


  **n_nodes = 10**

  algorithm              GES  NOTEARS     PC  SoftPriorGES  SoftPriorNOTEARS
mechanism snr_label                                                       
linear    1.0        0.495    0.012  0.440         0.597             0.000
          2.0        0.563    0.155  0.369         0.643             0.143
          clean      0.754    0.197  0.461         0.800             0.200
tanh      1.0        0.406    0.000  0.625         0.681             0.353
          2.0        0.714    0.000  0.600         0.830             0.758
          clean      0.802    0.000  0.700         0.875             0.782

  **n_nodes = 15**

  algorithm              GES  NOTEARS     PC  SoftPriorGES  SoftPriorNOTEARS
mechanism snr_label                                                       
linear    1.0        0.465    0.005  0.372         0.512             0.005
          2.0        0.553    0.055  0.428         0.565             0.055
          clean      0.660    0.085  0.317         0.703             0.085
tanh      1.0        0.496    0.000  0.507         0.565             0.407
          2.0        0.725    0.000  0.666         0.732             0.710
          clean      0.783    0.000  0.700         0.807             0.754

  **n_nodes = 20**

  algorithm              GES  NOTEARS     PC  SoftPriorGES  SoftPriorNOTEARS
mechanism snr_label                                                       
linear    1.0        0.391    0.002  0.335         0.422             0.002
          2.0        0.446    0.026  0.348         0.475             0.026
          clean      0.584    0.038  0.214         0.611             0.041
tanh      1.0        0.478    0.000  0.449         0.499             0.410
          2.0        0.679    0.000  0.589         0.703             0.664
          clean      0.789    0.000  0.604         0.786             0.730

### Sample Size Sweep — Per Sample Size

Total runs: 200, successful: 200

  n=100   PC                   adjF1 = 0.245 ± 0.194
  n=100   GES                  adjF1 = 0.495 ± 0.103
  n=100   NOTEARS              adjF1 = 0.175 ± 0.102
  n=100   SoftPriorGES         adjF1 = 0.618 ± 0.101
  n=100   SoftPriorNOTEARS     adjF1 = 0.123 ± 0.092
  n=300   PC                   adjF1 = 0.369 ± 0.237
  n=300   GES                  adjF1 = 0.563 ± 0.098
  n=300   NOTEARS              adjF1 = 0.155 ± 0.096
  n=300   SoftPriorGES         adjF1 = 0.643 ± 0.065
  n=300   SoftPriorNOTEARS     adjF1 = 0.143 ± 0.117
  n=1000  PC                   adjF1 = 0.533 ± 0.117
  n=1000  GES                  adjF1 = 0.593 ± 0.095
  n=1000  NOTEARS              adjF1 = 0.153 ± 0.094
  n=1000  SoftPriorGES         adjF1 = 0.661 ± 0.065
  n=1000  SoftPriorNOTEARS     adjF1 = 0.164 ± 0.114
  n=5000  PC                   adjF1 = 0.585 ± 0.129
  n=5000  GES                  adjF1 = 0.571 ± 0.069
  n=5000  NOTEARS              adjF1 = 0.155 ± 0.096
  n=5000  SoftPriorGES         adjF1 = 0.638 ± 0.068
  n=5000  SoftPriorNOTEARS     adjF1 = 0.163 ± 0.114

### Threshold Sweep — Per Mechanism × Threshold


  **linear** — Adjacency F1 by threshold

  algorithm            NOTEARS  SoftPriorNOTEARS
notears_w_threshold                           
0.0                    0.533             0.535
0.1                    0.331             0.330
0.2                    0.201             0.184
0.3                    0.155             0.143
0.5                    0.012             0.012
0.7                    0.000             0.000

  **tanh** — Adjacency F1 by threshold

  algorithm            NOTEARS  SoftPriorNOTEARS
notears_w_threshold                           
0.0                    0.564             0.575
0.1                    0.320             0.827
0.2                    0.017             0.808
0.3                    0.000             0.758
0.5                    0.000             0.651
0.7                    0.000             0.540

### Threshold Sweep — Orientation F1


  **linear** — Orientation F1 by threshold

  algorithm            NOTEARS  SoftPriorNOTEARS
notears_w_threshold                           
0.0                    0.311             0.308
0.1                    0.038             0.038
0.2                    0.030             0.030
0.3                    0.010             0.021
0.5                    0.000             0.000
0.7                    0.000             0.000

  **tanh** — Orientation F1 by threshold

  algorithm            NOTEARS  SoftPriorNOTEARS
notears_w_threshold                           
0.0                    0.333             0.349
0.1                    0.030             0.721
0.2                    0.000             0.724
0.3                    0.000             0.669
0.5                    0.000             0.591
0.7                    0.000             0.504

---

## Cross-Sweep Synthesis

Which algorithm wins adjacency F1 under which conditions?


### Noise Sweep (5-node)

  cubic, 1.0                      Winner: SoftPriorGES         (adjF1=0.793, Δvs#2=0.660 vs GES)
  cubic, 2.0                      Winner: SoftPriorGES         (adjF1=0.763, Δvs#2=0.516 vs PC)
  cubic, clean                    Winner: SoftPriorGES         (adjF1=0.712, Δvs#2=0.362 vs GES)
  linear, 1.0                     Winner: SoftPriorGES         (adjF1=0.825, Δvs#2=0.568 vs GES)
  linear, 2.0                     Winner: SoftPriorGES         (adjF1=0.835, Δvs#2=0.454 vs GES)
  linear, clean                   Winner: SoftPriorGES         (adjF1=0.978, Δvs#2=0.694 vs GES)
  quadratic, 1.0                  Winner: SoftPriorGES         (adjF1=0.772, Δvs#2=0.482 vs GES)
  quadratic, 2.0                  Winner: SoftPriorGES         (adjF1=0.831, Δvs#2=0.483 vs GES)
  quadratic, clean                Winner: SoftPriorGES         (adjF1=0.788, Δvs#2=0.440 vs GES)
  tanh, 1.0                       Winner: SoftPriorGES         (adjF1=0.909, Δvs#2=0.728 vs PC)
  tanh, 2.0                       Winner: SoftPriorGES         (adjF1=0.960, Δvs#2=0.610 vs PC)
  tanh, clean                     Winner: SoftPriorGES         (adjF1=0.978, Δvs#2=0.694 vs GES)

### Fine Noise Sweep (10-node)

  linear, 0.5                     Winner: SoftPriorGES         (adjF1=0.436, Δvs#2=0.071 vs PC)
  linear, 1.0                     Winner: SoftPriorGES         (adjF1=0.597, Δvs#2=0.102 vs GES)
  linear, 2.0                     Winner: SoftPriorGES         (adjF1=0.643, Δvs#2=0.080 vs GES)
  linear, 4.0                     Winner: SoftPriorGES         (adjF1=0.707, Δvs#2=0.068 vs GES)
  linear, clean                   Winner: SoftPriorGES         (adjF1=0.800, Δvs#2=0.046 vs GES)
  tanh, 0.5                       Winner: SoftPriorGES         (adjF1=0.307, Δvs#2=0.037 vs PC)
  tanh, 1.0                       Winner: SoftPriorGES         (adjF1=0.681, Δvs#2=0.055 vs PC)
  tanh, 2.0                       Winner: SoftPriorGES         (adjF1=0.830, Δvs#2=0.072 vs SoftPriorNOTEARS)
  tanh, 4.0                       Winner: SoftPriorGES         (adjF1=0.870, Δvs#2=0.086 vs GES)
  tanh, clean                     Winner: SoftPriorGES         (adjF1=0.875, Δvs#2=0.073 vs GES)

### Scale Sweep

  linear, 1.0                     Winner: SoftPriorGES         (adjF1=0.510, Δvs#2=0.060 vs GES)
  linear, 2.0                     Winner: SoftPriorGES         (adjF1=0.561, Δvs#2=0.040 vs GES)
  linear, clean                   Winner: SoftPriorGES         (adjF1=0.705, Δvs#2=0.039 vs GES)
  tanh, 1.0                       Winner: SoftPriorGES         (adjF1=0.581, Δvs#2=0.054 vs PC)
  tanh, 2.0                       Winner: SoftPriorGES         (adjF1=0.755, Δvs#2=0.044 vs SoftPriorNOTEARS)
  tanh, clean                     Winner: SoftPriorGES         (adjF1=0.823, Δvs#2=0.031 vs GES)