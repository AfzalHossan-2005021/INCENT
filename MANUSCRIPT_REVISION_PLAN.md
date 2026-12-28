# INCENT manuscript revision checklist

## 1. Prepare the mouse MERFISH data

- [x] **01** [Verified](scripts/prepare_data.ipynb) 31 sections from 12 donors. Kept three tuning donors separate from nine test donors and [documented prior use](merfish_benchmark/README.md#donors-and-pairs).
- [x] **02** Fix [nine within-age pairs, nine cross-age pairs and eight same-age controls](merfish_benchmark/alignment_pairs_and_controls.csv).
- [x] **03** Split [299 fitting genes and 75 evaluation genes](merfish_benchmark/alignment_and_heldout_genes.csv) before normalization and PCA. Load counts on demand.

## 2. Build 45 simulations

- [x] **04** Generated [27 standard pairs](merfish_benchmark/simulation_pairs.csv) from donors 8, 10 and 2 with seeds 0–2 and 25%, 50% and 75% overlap.
- [x] **05** From the nine 50% pairs, tripled the warp or removed 75% of source astrocytes in [separate tests](merfish_benchmark/README.md#simulations).
- [x] **06** [Verified](scripts/align_synthetic.ipynb) all 45 pairs, surviving matches and both masks. Flagged the nine standard seed-0 pairs for focused checks.

## 3. Set up fair comparisons

- [ ] **07** Check symmetric FOSCTTM, top-1 recovery and overlap IoU against known matches and masks. Count missing true partners as top-1 errors.
- [ ] **08** Retry PASTE2 in float64 on 1,000 cells and full tuning sections. Vary overlap and dummy points. Record solver warnings and failures.
- [ ] **09** Give each method the same tuning budget. Freeze parameters and scoring rules before testing. Log coverage, failures, runtime and peak memory.

## 4. Compare alignment methods

- [ ] **10** Run INCENT, moscot, STalign, PASTE2 and RAFT-UP on the same 45 simulations and 18 real pairs. Include expression-only FGW and SLAT on the nine focused simulations.
- [ ] **11** Report cell recovery and overlap IoU by simulation condition. Report held-out gene transfer correlation and coverage for within-age pairs and each age contrast. Show paired differences by donor and variation across seeds.

## 5. Check robustness and scalability

- [ ] **12** On the nine focused simulations, ablate hierarchy, cell-type and neighborhood terms, warm start and confidence weighting individually. Test a single seed candidate, no frontier expansion and no rigid scoring penalty separately.
- [ ] **13** Vary αc, λ, ωc, neighborhood radii and harmonic order one at a time around their defaults on the same nine pairs.
- [ ] **14** Score STalign's warped coordinates against true matches. Reuse the warps to test k = 4, 8, 16 and bandwidths of 0.5×, 1× and 2× the default.
- [ ] **15** Measure runtime and peak RAM and GPU memory at 1k, 5k, 10k and 20k cells per section on fixed hardware.

## 6. Check the aging claims

- [ ] **16** Run INCENT on the eight controls. Compare held-out gene scores within each cell type between cross-age pairs and matched same-age controls.
- [ ] **17** Correct SpatialDE tests for multiple comparisons. Preserve negative standardized values. Treat noise tests and SVR rankings as descriptive and limit claims to supported results.

## 7. Revise the manuscript

- [ ] **18** Correct Eq. 1 to cos(hθ) and sin(hθ). Define centroid distances as Dijkstra shortest paths on the Delaunay graph. Document solver settings, stopping rules, numerical safeguards and complexity.
- [ ] **19** Explain rigid and nonrigid alignment, baseline selection and limitations. Discuss RAFT-UP, FPGW, unbalanced COOT, FUGW, PASTE, PRECAST, SPACEL, CAST, SLAT, Spateo and GPSA.
- [ ] **20** Fix funding, links, rounding and jitter settings. Release reproducible code, versions and seeds. Map each reviewer comment to evidence, a correction or a limitation.
