# INCENT manuscript revision checklist

## 1. Prepare the mouse MERFISH data

- [x] **01** Checked [31 sections from 12 donors](merfish_benchmark/section_inventory.csv). Reserved donors 1, 3 and 12 for tuning. [Prior use](merfish_benchmark/README.md#donors-and-pairs) of donors 4, 5 and 11 and the within-donor pairs is documented.
- [x] **02** Verified [nine within-donor pairs, nine cross-age pairs and eight same-age, different-donor controls](merfish_benchmark/alignment_pairs_and_controls.csv), including both control links per cross-age pair.
- [x] **03** Split [299 fitting genes and 75 evaluation genes](merfish_benchmark/alignment_and_heldout_genes.csv) before normalization and PCA in [prepare_data.ipynb](scripts/prepare_data.ipynb).

## 2. Build the simulations

- [x] **04** Prepared [27 two-sided crops](merfish_benchmark/simulation_pairs.csv) across three donors, three seeds and 25%, 50% and 75% overlap. From the 50% pairs, tripled the warp or removed 75% of source astrocytes in [18 separate stress tests](merfish_benchmark/README.md#simulations).
- [x] **05** Checked [all 45 pairs](scripts/align_synthetic.ipynb), surviving matches and both masks. The nine standard seed-0 pairs have `focused=True`.

## 3. Verify the scores before tuning

- [x] **06** Updated [foscttm](src/evaluation.py) for shuffled, partial matches in both directions. [Verified](scripts/align_synthetic.ipynb) cFOSCTTM of 0 for perfect plans and 0.5 for uniform plans. Ties and missing predictions count as top-1 errors.
- [x] **07** Preserved both [footprint masks](src/core.py) before fallback. Verified per-side precision, recall and IoU for surviving matches and geometric overlap separately on all 45 simulations. Geometry excludes spurious cells.
- [x] **08** Verified [held-out transfer and coverage](merfish_benchmark/README.md#real-pairs) using constructed plans on all 26 real pairs and controls. Checked cell order, zero-count rows and shared recipients in both directions. Kept fitting costs and cell-type agreement supplementary.

## 4. Pilot the methods and freeze the settings

- [x] **09** [Tuned five methods](scripts/tune-hyperparameter.ipynb) on the same [crops](src/synthesize.py) from donors 1, 3 and 12 with 299 fitting genes. Of [54 reduced trials](merfish_benchmark/tuning_results.csv), 42 passed. Selected by mean top-1 across three successful donors. Documented the PASTE2 cost change, STalign initialization and RAFT-UP training and tolerance limits. Kept test data and evaluation genes out of tuning.
- [x] **10** [Checked PASTE2](scripts/run-paste2.ipynb) in float64 on 1,000 cells per side. All nine fixed-mass runs passed. On the [workstation](merfish_benchmark/README.md#workstation-findings), both timed-out overlap estimates and the GLM-PCA check finished. Full donor 12 transported the requested mass of 0.75 without EMD retries.
- [x] **11** [Froze settings](merfish_benchmark/README.md#tuning-and-full-pilot) and piloted each choice on full donor 12. All five returned plans on the [workstation](merfish_benchmark/workstation_results.csv). INCENT hit an iteration limit. STalign recovered no top-1 matches. Keep [reduced comparisons](merfish_benchmark/README.md#reduced-comparisons) separate.
- [x] [Repeated full donor 12](merfish_benchmark/incent_emd_check.csv) with the inner EMD limit raised to 1,000,000. The warning cleared. Top-1 increased from 32.93% to 33.27%. The higher limit alone explains little of the low recovery.
- [x] [Checked footprint retention on CUDA](merfish_benchmark/README.md#check-footprint-retention-on-cuda) on full donor 12. The masks retained 1,538 of 4,559 true pairs, limiting top-1 to 33.74%. Observed top-1 was 33.27%. A CPU diagnostic points to the initial alignment as a likely source of exclusions. The frozen settings remain unchanged.
- [x] [Tested a rigid correction using fitting PCs](merfish_benchmark/README.md#test-the-initial-alignment) on donors 1, 12 and 3. Full CPU masks retained 95.50%, 95.59% and 96.53% of true pairs. [Reduced top-1](merfish_benchmark/registration_reduced.csv) improved on all three. Keep the correction opt-in.
- [x] [Verified six full CUDA tuning runs](merfish_benchmark/README.md#full-tuning-results-on-cuda). All three donors passed the paired checks. Mean top-1 rose from 47.50% to 93.20%. Report the original donor 1 CPU and CUDA retention discrepancy separately.

## 5. Compare methods and isolate each contribution in mouse data

- [x] [Verified all 18 focused CUDA runs](merfish_benchmark/README.md#focused-registration-ablation). Top-1 improved on all nine seed-0 pairs from three held-out donors. Mean top-1 rose from 80.14% to 93.86%. The largest gains were at 25% overlap.
- [x] [Verified all 90 INCENT simulation runs](merfish_benchmark/README.md#registration-results-across-all-45-simulations). The [45 paired results](merfish_benchmark/registration_paired.csv) include 35 improvements, seven ties and three declines. Strong warps remain a limitation. Both variants recovered zero true pairs on donor 2, seed 1 under strong warp.
- [x] [Verified nine focused PASTE2 runs](merfish_benchmark/README.md#paste2-simulation-comparison). All transported mass 0.75. One inner EMD retry succeeded. Mean top-1 was 93.76% for PASTE2 and 93.86% for corrected INCENT. PASTE2 led on six pairs.
- [x] [Compared PASTE2 across 45 simulations](merfish_benchmark/README.md#paste2-results-across-all-45-simulations). It finished 43 within one hour each and both [extended retries](merfish_benchmark/paste2_timeout_retries.csv) succeeded. The [paired table](merfish_benchmark/paste2_paired.csv) preserves both timeouts. PASTE2 led corrected INCENT by 0.24 percentage points on standard crops and 24.21 points under strong warp.
- [ ] [Retry the nine moscot jobs](merfish_benchmark/README.md#moscot-simulation-comparison) with `python -m src.pilot moscot --focused --retry-workers`. The original workers exited during command parsing. The corrected launcher passed a reduced subprocess test. Verify full results before running the other 36 pairs.
- [x] [Checked donor 11 hemisphere imbalance](merfish_benchmark/README.md#donor-11-hemisphere-imbalance) separately on full CPU masks. Balanced and unbalanced solvers both selected about half of slice 1. Their target masks disagreed most for 2 → 1. Anatomical correctness is unresolved.
- [ ] **12** Run [INCENT](scripts/run_incent.ipynb), [moscot](scripts/run_moscot.ipynb), [STalign](scripts/run_stalign.ipynb), PASTE2 and [RAFT-UP](https://github.com/L1feiyu/raftup_repo) on 45 simulations and 18 real pairs. Log hardware, wall time, peak process RAM, GPU memory and solver status. Report failures, empty footprints and coarse fallbacks separately.
- [ ] **13** On the nine focused pairs, add expression-only FGW (`pairwise_align` with β = γ = 0), [PASTE and CAST](scripts/run_moscot.ipynb) and [SLAT](https://slat.readthedocs.io/en/latest/tutorials/basic_usage.html). Include PRECAST, SPACEL, Spateo and GPSA if they return matches or aligned coordinates from the same inputs within budget. Document each exclusion.
- [ ] **14** Compare full INCENT with six [one-at-a-time ablations](src/core.py) on those nine pairs. Test flat `pairwise_align` with unchanged weights, β = 0 alone, γ = 0 alone, no footprint restriction, no warm start and uniform marginals. Report changes in recovery, coverage, time and memory.
- [ ] **15** Score STalign's simulated warps directly by nearest-neighbor recovery and true-partner distance. Reuse saved warps for Gaussian plans with k = 4, 8, 16 and bandwidths of 0.5×, 1×, 2× the median positive 8-neighbor distance. Show sensitivity of recovery and real gene transfer.
- [ ] **16** Report paired differences and completion counts by condition, within age and separately for 4–24, 4–90 and 24–90 weeks. Compare each stress test with its matched 50% run. Show donor means and seed ranges. Identify reused donors and sections. The 45 simulations represent three parent sections.

## 6. Check the mouse aging claims

- [ ] **17** Compute the [age score](scripts/downstream_analysis.ipynb) as weighted distance divided by the cell's actual transported mass. Leave zero-mass cells unscored. Run INCENT once per control. Compare each cross-age endpoint with its linked control on the same mapped cells within type. Repeat with held-out expression alone.
- [ ] **18** Report [noise sensitivity](scripts/statistical_analysis.ipynb) as score changes. Preserve signed standardized values. Explain why 100 draws give p-value limits of 1/101 and 1, then remove noise-based significance claims. Apply Benjamini–Hochberg correction across SpatialDE tests.
- [ ] **19** Treat SVR rankings as descriptive because predictors enter the score. Remove driver claims and unrelated citations. If contrasts vary across donors or disappear against controls, report cross-section dissimilarity and discuss batch and composition effects.

## 7. Validate alignment on human brain MERFISH

- [x] **20** Verified 17 samples from 10 donors with 247 shared genes. Donors 1278, 4638, 5288, 6052, 5887, 5451 and 5657 each provide one candidate pair.
- [ ] **21** Check source records for comparable cortical regions and record the [imaging batch](https://www.nature.com/articles/s41586-025-09435-8) before alignment. Document exclusions. All files have `slice=0`, so sample names alone cannot establish adjacency.
- [ ] **22** In [prepare_data.ipynb](scripts/prepare_data.ipynb), read counts from `.X` and compute shared cell types across all samples. Keep the same cells for every method and report the fraction labeled `unknown*` per sample. Split sorted gene symbols once with NumPy seed 42. Use 198 genes for normalization, PCA and alignment. Reserve 49 for scoring.
- [ ] **23** Run INCENT, moscot, STalign, PASTE2 and RAFT-UP on every eligible pair with the mouse settings frozen in step 11 (up to 35 runs). Report held-out gene transfer and coverage from step 08, runtime, peak memory and failures by donor and batch. Keep human results separate from the mouse experiments.

## 8. Revise the manuscript

- [ ] **24** Match [hierarchical.py](src/hierarchical.py) and [utils.py](src/utils.py). Use cos(hθ) and sin(hθ). Define centroid distance by Dijkstra on the undirected Delaunay graph with Euclidean edge lengths. Unreachable pairs receive twice the largest finite distance. Tabulate coarse FUGW and fine Frank–Wolfe FGW regularization, scaling, initialization, precision, stopping criteria, iteration limits and numerical safeguards.
- [ ] **25** Compare inputs, overlap assumptions and outputs in one table. Distinguish rigid INCENT from nonrigid STalign. Discuss RAFT-UP, [FPGW](https://arxiv.org/abs/2502.09934), [unbalanced COOT](https://arxiv.org/abs/2205.14923) in single-cell integration and [FUGW](https://proceedings.neurips.cc/paper_files/paper/2022/hash/8906cac4ca58dcaf17e97a0486ad57ca-Abstract-Conference.html) in neuroimaging. Disclose that supplied labels may reflect the full gene panel.
- [ ] **26** Base the abstract and conclusions on recovery, overlap, held-out transfer and measured resource use. Fix the funding placeholder, repository and archive links, rounding, train/test R² and figure-specific jitter settings. Close each review point with a result, correction or explicit limitation.
