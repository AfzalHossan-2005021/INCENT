# Mouse brain MERFISH benchmark

The [section inventory](section_inventory.csv) lists 31 sections, 12 donors and 378,918 cells. The [gene split](alignment_and_heldout_genes.csv) reserves 75 of 374 genes for evaluation using sorted Ensembl IDs and NumPy seed 42. Both sets of counts come from the original sections on demand.

```python
from src.synthesize import load_pair, load_heldout_pair

source, target = load_pair("X4-24-1")
# After alignment, load scoring counts in the same cell order.
source_eval, target_eval = load_heldout_pair("X4-24-1")
```

`load_pair` uses only the 299 fitting genes. It stores raw counts in `layers["counts"]`, normalizes each cell to 10,000 counts, applies log1p and computes 50 joint PCs. The supplied cell-type labels may reflect the full panel. For scoring, match observation IDs and retain zero-count rows.

## Donors and pairs

- [Tuning](../scripts/tune-hyperparameter.ipynb) uses donors 1, 3 and 12. Keep crops with their parent donor. Nine donors are assigned to testing. Donors 4, 5 and 11 appeared in an [earlier sweep](../scripts/reg-m-sensitivity.ipynb), and the within-donor pairs were used previously.
- The [pair list](alignment_pairs_and_controls.csv) contains nine within-donor pairs (`W`), nine cross-age pairs (`X`) and eight same-age, different-donor controls (`C`). Each cross-age endpoint links to its closest control by tissue composition.
- Three triplets cover 4, 24 and 90 weeks. Two test donors supply the three 24-week sections. Report results by donor. Tissue similarity sums the smaller cell fraction for each tissue across a pair. True spatial overlap is unknown.

## Simulations

The [45 pairs](simulation_pairs.csv) use the largest test section per age outside the previous sensitivity sweep. These are 4 weeks (donor 8, slice 0), 24 weeks (donor 10, slice 0) and 90 weeks (donor 2, slice 1). Only the last is bilateral. These are repeated simulations on three donors. They cannot isolate age or hemisphere effects.

For each donor and seed (0–2), project the cells onto a random axis and scale its range to [0, 1]. The target covers the upper half. Slide an equally wide source window to reach each requested overlap using surviving parent IDs. `actual_overlap` is twice the number of matches divided by the total cells in both crops. `overlap_source` and `overlap_target` give each side's matched fraction.

| Condition | Pairs | Change |
| --- | ---: | --- |
| Standard | 27 | Target 25%, 50% and 75% overlap. The nine seed-0 pairs have `focused=True`. |
| Strong warp | 9 | Triple the 50% pair's warp amplitude from 1% to 3% of the target crop diagonal. |
| Class imbalance | 9 | Randomly remove 75% of source astrocytes (`Astro`) from each 50% pair. Keep the same windows. Measured overlap falls to 47.8–49.3%. |

The [simulator](../src/perturb.py) perturbs only the target. It applies 10% dropout, a thin-plate spline, jitter, rigid motion, cell-type-specific expression noise, 10% label flips and spurious cells numbering 10% of survivors. Each donor and seed reuses the same target cells across conditions. The loader uses only the 299 fitting genes, shuffles and anonymizes rows, and computes joint PCA after perturbation.

`source_to_target` and `target_to_source` use zero-based indices and −1 for unmatched rows. Filter by `source_overlap` or `target_overlap` before indexing. Empty target IDs denote spurious cells. These masks measure surviving cell correspondence. Geometric overlap can differ.

## Scoring

Keep plans in input order with source cells in rows and target cells in columns. Load truth or held-out counts only after fitting.

### Simulated pairs

```python
from src import hierarchical_pairwise_align, foscttm, footprint_scores
from src.synthesize import load_simulation, load_simulation_truth

pair_id = "4wk_d8_s0_seed0_50_standard"
source, target = load_simulation(pair_id)
pi, footprint = hierarchical_pairwise_align(source, target, return_footprint=True)
truth = load_simulation_truth(pair_id)
recovery = foscttm(pi, truth)
overlap = footprint_scores(footprint, truth)
```

- **Recovery.** Each matched cell ranks its true partner against every opposing cell. cFOSCTTM uses midranks divided by the number of other candidates and averages the two directions. Lower is better. Top-1 requires the unique largest positive weight. Ties and abstentions count as misses.
- **Footprint.** Report precision, recall and IoU on each side. The `overlap` scores use surviving partners. The `geometry` scores use the original crop windows and parent coordinates, excluding spurious target cells. The masks precede any empty-mask replacement. Report `empty`, `skipped` and `coarse_fallback` separately. Missing masks have no footprint scores.

### Real pairs

For each completed method, keep its plan with the exact cell IDs used for its rows and columns. Pass all successful methods for a pair together. Dense and SciPy sparse plans are supported.

```python
from src import score_heldout_pair

# Use the IDs saved with each completed plan for X4-24-1.
plans = {"INCENT": (pi_incent, source_ids_incent, target_ids_incent),
         "moscot": (pi_moscot, source_ids_moscot, target_ids_moscot)}
rows = score_heldout_pair("X4-24-1", plans)
```

Transfer raw counts for the 75 held-out genes by normalizing the weights for each recipient. Keep zero-count cells. Report the mean per-gene Pearson correlation, eligible gene count and fraction of recipients with positive mass in each direction. Skip constant genes. Correlation is undefined with fewer than three recipients or no eligible genes.

Each method gets two rows. `mapped` uses its own recipients. `common` uses the intersection across methods in each direction with predictions unchanged. The overall correlation and coverage average both directions. Keep fitting-gene cosine cost, neighborhood JSD and cell-type agreement in the supplement.

## Tuning and full pilot

The [pilot notebook](../scripts/tune-hyperparameter.ipynb) uses the standard simulation generator with seed 42. It keeps tuning data in `data/merfish_benchmark/tuning.h5`, separate from the 45 test simulations.

| Donor | Slice | Nominal overlap | Full source × target | Full matches | Reduced matches |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 25% | 13,468 × 9,668 | 2,892 | 250 |
| 12 | 1 | 50% | 9,979 × 8,257 | 4,559 | 500 |
| 3 | 0 | 75% | 12,302 × 10,293 | 8,473 | 750 |

For each reduced pair, sample 1,000 cells per side with NumPy seed `[42, donor_id]`. Draw complete pairs in proportion to the observed overlap, fill each side with its own unmatched cells and shuffle independently. Recompute the 50 joint PCs on these cells. Only the sampler and evaluator see the simulation IDs. The [adapters](../src/pilot.py) receive fitting data without the overlap, partner maps or 75 evaluation genes.

Select the highest unweighted mean bidirectional top-1 across the three donors. Require all three runs to succeed. Break ties by grid order, starting with the default. Each overlap level uses a different donor. These scores select parameters and cannot establish generalization or an effect of overlap. Run the winner once on full donor 12 to check feasibility. Keep the choice even if that run fails.

### Candidate settings

- **INCENT** uses `hierarchical_pairwise_align` with α = 0.5, β = 0.1, γ = 0.5, cluster α = 1, δ = 0.75, `reg_m=1`, mesoregion seed 0 and the default footprint, warm start and confidence marginals. Try α, β and γ at 0.25 one at a time. Exclude empty footprints and coarse fallbacks.
- **PASTE2** uses α = 0.1, normalized spatial costs and the package's overlap estimator or fixed `s` of 0.25, 0.50 or 0.75. The initial GLM-PCA attempt on donor 1 reached the time limit before transport. The simulated target has perturbed log expression. Use float64 Euclidean distances on the 50 fitting PCs for every setting, including the estimator's 20 candidates. The [diagnostics](../scripts/run-paste2.ipynb) check finite costs, POT warnings and final mass within 0.000001 of `s`. Use one dummy per side and retry an inner iteration warning once at 2,000,000 iterations after 1,000,000.
- **moscot** uses `AlignmentProblem` with joint PCs, spatial normalization, mean cost scaling, full rank, ε = 0.01, threshold 0.001, α = 0.5 and both τ = 1. Try α = 0.25, α = 0.75 or both τ = 0.9. Require the solver's convergence flag.
- **STalign** uses `align_cells` with the Torch backend, pixel size 15, blur 30, EM and 500 iterations at each pooling factor (4 and 2). Compare the default, `epV=50` and initialization by a rigid fit to reciprocal nearest neighbors in the 50 fitting PCs with image prefit disabled. Only the last option uses expression. Transform source points in row-column order. Use a row-normalized Gaussian over eight target neighbors with bandwidth equal to the median positive distance across those queries.
- **RAFT-UP** uses all 299 scaled fitting genes, three-layer alpha-shape graphs, 100 hidden units and learning rate 0.0002. The 3,500-epoch tutorial run exceeded the limit on donor 1. Use 100 epochs, 64 max-min anchors per side and sparse FsGW with feature cutoff 0.2. Compare spatial cutoffs 206 and 412. Keep the largest entry per anchor row and recover with ten neighbors on each side, spatial cutoff 206, feature cutoff 0.4 and ε = 0.01. Both cutoffs reached the recovery iteration limit on donor 1 with error 1.30 × 10⁻⁷ at tolerance 10⁻⁸. Exclude those plans. The third setting uses 206 and recovery tolerance 10⁻⁶.

### Pilot findings

The [trial table](tuning_results.csv) includes 54 reduced trials. Of these, 42 passed, ten missed convergence and two timed out. Only settings with three successful donors were eligible. The means below are tuning results.

| Method | Frozen choice | Mean top-1 on 1,000 cells per side | Full donor 12 |
| --- | --- | ---: | --- |
| INCENT | γ = 0.25 | 75.88% | Memory limit |
| PASTE2 | Fixed `s=0.75`, shared PC cost | 98.62% | Memory limit |
| moscot | Default balanced settings | 92.17% | Time limit |
| STalign | Rigid initialization from fitting PCs | 57.08% | Completed, 0% top-1 |
| RAFT-UP | 100 epochs, cutoff 206, recovery tolerance 10⁻⁶ | 14.26% | Memory limit |

In the table of individual trials, `selected` identifies the frozen setting, including on a failed full pilot. `status` identifies whether the run passed. Blank recovery scores indicate failed or interrupted runs. The five methods can be compared together on reduced samples under these limits.

The [PASTE2 checks](../scripts/run-paste2.ipynb) covered all nine fixed masses across the three donors. The overlap estimator timed out on donors 1 and 12 and estimated 1.0 for donor 3. The ten completed runs returned the requested mass with 145 inner EMD solves and zero retries. The full pilot exceeded the original memory limit. See the [workstation results](#workstation-findings) for the larger run.

Both image-only STalign settings averaged 0.10% top-1. The expression-assisted setting improved recovery on the reduced crops. On full donor 12 the initial rigid transform put only 1 of 4,559 source cells closest to its true target. The final plan recovered none at top 1. A perfect plan in the same row order recovered all 4,559. Count this as a completed run with poor recovery.

### Reduced comparisons

Keep full and reduced results in separate tables. Use `subset=True` for **every method** in a reduced comparison. Pass it to both `load_simulation` and `load_simulation_truth` to rebuild partner maps and masks in the sampled order. On real data, pass it to `load_pair` and `score_heldout_pair`. Each section uses 1,000 rows drawn without replacement with NumPy seed `[42, donor_id, slice_id]`, sorted in source order. Reused sections keep identical cells in every pair and control. Compute joint PCs after sampling. Use the full data only with the default `subset=False`.

### Environment and limits

Use CPU workers with Python, NumPy and Torch seed 42. Set OpenMP, MKL, OpenBLAS and Numba thread counts to two. The pilot ran on Windows with an i7-11390H and 8 GB RAM. Allow 240 seconds per setting and 2,560 MiB per worker. Poll every 0.2 seconds. The full pilots also check private memory on Windows to limit paging. A timeout, memory stop, solver error or invalid plan has no recovery score.

The table records solver and scoring seconds for completed runs. Time limits include loading and worker startup. A worker can reuse the same feature cost for a donor's settings. `peak_mib` is the worker's peak working set through that setting. `private_mib` records the Windows private memory observed on interrupted full runs. Polling can catch an allocation after it crosses the limit. Some tuning workers ran concurrently. Use the times for feasibility only.

| Component | Pilot versions |
| --- | --- |
| INCENT | Alignment and solver code at `c921243` |
| Shared | Python 3.10.0, NumPy 2.2.6, SciPy 1.15.3, pandas 2.2.3, scikit-learn 1.7.2, AnnData 0.10.9, Scanpy 1.10.3, h5py 3.15.1, Numba 0.63.1, psutil 7.2.2, Torch 2.5.0, POT 0.9.6.post1 |
| PASTE2 | paste2 1.0.1, NetworkX 3.4.2 |
| moscot | moscot 0.4.3, JAX and jaxlib 0.6.2, ott-jax 0.5.1, Flax 0.10.7, Diffrax 0.7.0, Equinox 0.12.2, Lineax 0.0.8, Optimistix 0.0.10, orbax-checkpoint 0.11.13 |
| STalign | [STalign 8a84bf1](https://github.com/JEFworks-Lab/STalign/tree/8a84bf1facc5173f7155400867a09c302125904e), pynrrd 1.1.4 |
| RAFT-UP | [RAFT-UP b169cb1](https://github.com/L1feiyu/raftup_repo/tree/b169cb1e58abf7e213655d5d2861d9d61425d70d), [SCAN-IT ebf3894](https://github.com/zcang/SCAN-IT/tree/ebf38949eea9348cd1791f392789a8a8c0ae1e47), torch-geometric 2.6.1, GUDHI 3.13.0 |

## Ubuntu workstation rerun

For the 64 GB workstation, copy `data/phase4-inputs.zip` from the original computer to `~/Downloads/` separately. Git ignores `data/`. The archive contains the three original tuning sections, the shared tuning crops and the local Python sources for the pinned STalign, SCAN-IT and RAFT-UP versions. Extract it once from the repository root.

Run `nvidia-smi` first and check that the RTX 5060 Ti appears. The commands below use [uv](https://docs.astral.sh/uv/getting-started/installation/) for Python 3.10 and the [PyTorch CUDA 12.8 wheel](https://pytorch.org/get-started/previous-versions/).

```bash
sudo apt update
sudo apt install -y git unzip pipx
pipx install uv
unzip -n ~/Downloads/phase4-inputs.zip
~/.local/bin/uv venv --python 3.10 --seed .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r merfish_benchmark/requirements-pilot.txt
python -m pip check
python -m src.pilot workstation check
```

After the check passes, run the following stages from the same terminal.

```bash
python -m src.pilot workstation full
python -m src.pilot workstation diagnostics
python -m src.pilot workstation verify
```

The five full pilots reuse donor 12 and the original choices. CUDA is enabled for INCENT, STalign and RAFT-UP training. The PASTE2 and moscot workers use CPU. Run one job at a time with four threads for BLAS and Numba, a 48 GiB process memory limit and a one-hour timeout per job. GPU memory is separate.

The four reduced diagnostics retry overlap estimation on donors 1 and 12, GLM-PCA on donor 1 and 3,500 training epochs on donor 1. GLM-PCA checks feasibility only because the simulated target is log-normalized. These runs cannot change the frozen settings.

Each attempt is saved to `merfish_benchmark/workstation_results.csv`. Verification checks for all nine cases and prints their status, including failures. Local logs stay in `data/phase4/workstation/`. To resume, reactivate the environment and repeat the interrupted command. To retry failed GPU runs on CPU, append `--cpu --retry-failed` to the relevant stage. The original results remain in `tuning_results.csv`.

### Workstation findings

The [nine workstation records](workstation_results.csv) cover one full tuning pair and four reduced diagnostics. All five methods returned plans for donor 12 (9,979 × 8,257 cells, 4,559 known matches). These measurements do not establish performance on held-out donors.

| Full donor 12 | Top-1 | cFOSCTTM | Wall time | Solver check |
| --- | ---: | ---: | ---: | --- |
| INCENT | 32.93% | 0.33156 | 27.65 s | Provisional, inner iteration warning |
| PASTE2 | 93.91% | 0.02051 | 655.40 s | Mass 0.75, ten EMD calls, no retries |
| moscot | 90.52% | 0.00010 | 492.48 s | Converged |
| STalign | 0.00% | 0.50049 | 10.62 s | Completed with no top-1 hits |
| RAFT-UP | 1.04% | 0.40157 | 733.98 s | Recovery met the 10⁻⁶ tolerance |

The original INCENT record says `ok` but contains POT's iteration-limit warning. Verification flags it as `iteration_limit` and leaves the original CSV intact. The [separate CUDA check](incent_emd_check.csv) raised the inner `numItermaxEmd` limit from 100,000 to 1,000,000 with γ = 0.25. It reported no warnings. Top-1 rose from 32.93% to 33.27% (31 extra hits across 9,118 directional queries). cFOSCTTM was 0.33156 in both runs to five decimals. Wall time rose from 27.65 s to 40.07 s. Increasing this limit alone had little effect on recovery.

On the reduced crops PASTE2 estimated 1.00 and 0.60 for donors 1 and 12, whose known matched fractions were 0.25 and 0.50. Its GLM-PCA feasibility check completed. The 3,500-epoch RAFT-UP diagnostic missed the recovery tolerance with final error 1.56 × 10⁻⁶. The frozen choices are unchanged.

### Check footprint retention on CUDA

INCENT refines only cells inside its predicted overlap. If either cell of a true pair is excluded, its transport entry must be zero and neither direction can earn a top-1 hit. The fraction of true pairs with both cells retained therefore bounds top-1 for that run.

On full donor 12, the CUDA console check below retained 1,538 of 4,559 true pairs (33.74%). Top-1 was 33.27%, matching the [EMD check](incent_emd_check.csv). Neither workstation CSV stores the masks.

Top-1 counts both directions. INCENT recovered 3,034 of the 3,076 directions still possible after masking (98.63%). The masks excluded 3,021 pairs, so perfect ranking with those masks could improve overall top-1 by only 0.46 percentage points.

Local CPU checks with NumPy and PyTorch both retained 425 of 500 pairs (85.00%) on the reduced crop and 1,478 of 4,559 (32.42%) on the full crop. To isolate the effect of initial alignment on the full CPU crop, we fitted a [rigid transform](../src/hierarchical.py) from the aligned target to the source using all 4,559 known pairs. With that correction, the [same footprint detector](../src/core.py) retained 4,384 pairs (96.16%). This control used ground truth and measured retention only. It points to initial alignment as a likely source of exclusions on this tuning pair. All frozen settings are unchanged.

Run this from the repository root in the activated Ubuntu environment to measure both quantities together. This uses the tuning pair only and leaves the reports unchanged.

```bash
PYTHONHASHSEED=42 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 python - <<'PY'
import random
import numpy as np
import torch
from src import tuning, hierarchical_pairwise_align, foscttm

if not torch.cuda.is_available():
    raise RuntimeError("Use the CUDA workstation for this check.")
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
a, b = tuning.tuning_pair(12, full=True)
plan, masks = hierarchical_pairwise_align(
    a, b, gamma=0.25, numItermaxEmd=1_000_000, use_gpu=True, return_footprint=True
)
if masks["empty"] or masks["skipped"] or masks["coarse_fallback"]:
    raise RuntimeError("No valid restricted refinement.")
truth = tuning.tuning_pair(12, full=True, truth=True)
target = truth["source_to_target"]
i = np.flatnonzero(target >= 0)
kept = masks["source"][i] & masks["target"][target[i]]
score = foscttm(plan, truth, chunk_size=128)["top1"]
print("Retained pairs", kept.sum(), "of", len(i))
print("Maximum possible top-1", kept.mean(), "observed top-1", score)
if kept.any():
    print("Top-1 among retained pairs (both directions averaged)", score / kept.mean())
PY
```

### Test the initial alignment

The frozen method can place a crop over the wrong tissue before selecting cells. In exploratory full CPU checks, fitting the selected cluster centers directly retained 0 of 2,892 pairs on donor 1. Lowering `reg_m` to 0.1 produced nonfinite coarse plans on all three donors. A single least-squares fit on reciprocal PC neighbors also chose the wrong reflection on donor 1.

The [optional correction](../src/hierarchical.py) uses only the 50 joint PCs of the 299 fitting genes. It finds reciprocal Euclidean nearest neighbors and discards ties. With at least 10 anchors it samples 64 triples (seed 42), skips collinear configurations and chooses the rigid fit with the smallest median residual. Reflections are allowed. It refits using anchors within three grid spacings. A strict majority must then lie within three spacings and the median residual must improve. Otherwise the original alignment is kept.

Set `refine_footprint=True` in [hierarchical_pairwise_align](../src/core.py) to try the correction before rasterization. The grid, dilation, warm-start rule, marginals and fine solver settings are unchanged. Each arm uses `gamma=0.25` and `numItermaxEmd=1_000_000`. The default remains off.

| Tuning donor | Nominal overlap | Full CPU retained, original | Full CPU retained, corrected | Reduced top-1, original | Reduced top-1, corrected |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 25% | 11 / 2,892 (0.38%) | 2,762 / 2,892 (95.50%) | 57.00% | 98.60% |
| 12 | 50% | 1,478 / 4,559 (32.42%) | 4,358 / 4,559 (95.59%) | 84.70% | 98.30% |
| 3 | 75% | 7,592 / 8,473 (89.60%) | 8,179 / 8,473 (96.53%) | 85.93% | 99.80% |

The full CPU check stopped at the masks. Both source and target overlap IoU improved on each crop. Shuffling the target coordinates relative to the PCs with NumPy seed 42 rejected the correction on all three full crops. The [reduced runs](registration_reduced.csv) include final ranking on 1,000 cells per side. Both donor 3 runs warned about an ambiguous macro-overlap seed. Simulations share expression profiles across perturbed copies of cells. Distinct real sections may have much weaker reciprocal matches.

### Full tuning results on CUDA

All [six full runs](registration_cuda.csv) completed on the RTX 5060 Ti with no warnings, empty masks or coarse fallbacks. Both versions used the higher EMD limit. The correction activated on each donor. The rule set before the run required higher top-1 and no worsening of cFOSCTTM, retention or either side's overlap IoU on each donor. All three comparisons passed.

| Donor | Top-1 | cFOSCTTM | Pair retention | Source IoU | Target IoU |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 24.31% → 94.74% | 0.3780 → 0.0239 | 24.52% → 95.44% | 0.064 → 0.807 | 0.326 → 0.817 |
| 12 | 33.27% → 93.73% | 0.3316 → 0.0222 | 33.74% → 95.70% | 0.223 → 0.870 | 0.352 → 0.858 |
| 3 | 84.92% → 91.12% | 0.0657 → 0.0333 | 89.09% → 96.55% | 0.784 → 0.872 | 0.853 → 0.893 |

Each cell shows original → corrected. Equal-weight donor means changed from 47.50% to 93.20% for top-1 and from 0.2584 to 0.0264 for cFOSCTTM. Wall time fell on donors 1 and 12 and rose from 51.29 to 55.70 seconds on donor 3. Peak PyTorch allocation reached 15,202.9 MiB. The original donor 1 retention differed sharply across CPU and CUDA runs (0.38% and 24.52%). Keep backend comparisons separate. Each tuning donor represents only one overlap level.

To reproduce the tuning check, use the Ubuntu environment and Phase 4 inputs. This command rewrites the CUDA tuning report.

```bash
source .venv/bin/activate
python -m src.pilot registration
```

For local reproduction, append `--masks` for full CPU masks only or `--reduced` for the paired CPU study. The optional `--cpu` runs full refinement on a high-memory CPU and writes a separate report. Keep devices separate.

### Focused registration ablation

All [18 CUDA runs](registration_focused_cuda.csv) completed without warnings, empty masks or coarse fallbacks. The nine [focused simulations](simulation_pairs.csv) use three held-out donors at seed 0. Both arms used all cells, the same 299 fitting genes, `gamma=0.25` and `numItermaxEmd=1_000_000`. Only `refine_footprint` changed. The correction activated on every pair.

| Nominal overlap | Original top-1 | Corrected top-1 | Change (pp) | cFOSCTTM | True pairs retained |
| --- | ---: | ---: | ---: | ---: | ---: |
| 25% | 62.20% | 94.17% | +31.98 | 0.1843 → 0.0206 | 64.05% → 97.05% |
| 50% | 90.92% | 93.93% | +3.00 | 0.0370 → 0.0235 | 92.86% → 97.28% |
| 75% | 87.29% | 93.48% | +6.19 | 0.0548 → 0.0197 | 89.33% → 97.13% |
| All | 80.14% | 93.86% | +13.72 | 0.0920 → 0.0213 | 82.08% → 97.16% |

Each pair has equal weight. Arrows show original → corrected. Changes use unrounded scores. Top-1 improved most at 25% overlap for each donor. The table below gives the paired top-1 changes in percentage points.

| Donor | 25% | 50% | 75% | Mean |
| ---: | ---: | ---: | ---: | ---: |
| 8 | +50.46 | +1.57 | +11.46 | +21.16 |
| 10 | +23.05 | +2.48 | +2.77 | +9.43 |
| 2 | +22.42 | +4.96 | +4.34 | +10.58 |

All nine pairs improved on cFOSCTTM, retention and both overlap IoUs. Mean source IoU rose from 0.578 to 0.866 and target IoU from 0.600 to 0.876. Mean wall time fell from 46.44 to 28.98 seconds. Peak PyTorch allocation increased in six comparisons and reached 15,256.1 MiB across the runs. The three crops per donor share a parent section and target. These results cover one simulation seed and do not establish performance on real sections.

#### Reproduce the focused runs

Copy `data/phase5-inputs.zip` to `~/Downloads/` on Ubuntu separately. Git ignores the archive. It contains `data/merfish_benchmark/simulations.h5` and the three parent sections from the section inventory. From the repository root, run

```bash
git pull --ff-only
source .venv/bin/activate
unzip -n ~/Downloads/phase5-inputs.zip
python -m src.pilot registration --focused
```

The runner saves each of 18 attempts in `merfish_benchmark/registration_focused_cuda.csv`. Repeat the last command to resume missing attempts. It preserves recorded failures and returns a nonzero exit status if any attempt failed or reached an iteration limit. Bring back the CSV even if some trials failed. Logs are in `data/phase4/workstation/`.

### Remaining registration simulations

Use the already extracted Phase 5 inputs on Ubuntu. Keep both variants and their settings unchanged. The remaining 36 pairs include 18 standard crops at seeds 1 and 2, nine strong warps and nine class-imbalance tests at seeds 0–2. The command excludes the nine focused pairs.

```bash
git pull --ff-only
source .venv/bin/activate
python -m src.pilot registration --remaining
```

Repeat the last command to resume missing attempts. Keep any failures.

### Registration results across all 45 simulations

All [72 remaining](registration_remaining_cuda.csv) and [18 focused](registration_focused_cuda.csv) runs completed on CUDA without warnings, skipped detection, empty masks or coarse fallbacks. The [paired table](registration_paired.csv) joins the reports to the simulation design by pair ID. Each pair has equal weight. Top-1 increased on 35 pairs, was unchanged on seven and fell on three. The correction activated on 38 pairs. The seven inactive cases remain in all summaries.

| Condition | Original top-1 | Corrected top-1 | cFOSCTTM, original → corrected | Active | Corrected top-1 range across seeds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard 25% | 51.40% | 94.38% | 0.2331 → 0.0218 | 9/9 | 93.81–95.14% |
| Standard 50% | 77.56% | 94.02% | 0.1072 → 0.0240 | 9/9 | 93.33–94.82% |
| Standard 75% | 79.60% | 93.82% | 0.0933 → 0.0196 | 9/9 | 93.45–94.54% |
| Astrocyte depletion | 78.20% | 94.51% | 0.1018 → 0.0169 | 9/9 | 94.29–94.67% |
| Strong warp | 69.97% | 69.17% | 0.1430 → 0.1468 | 2/9 | 58.58–84.43% |
| All | 71.35% | 89.18% | 0.1357 → 0.0458 | 38/45 | 87.07–92.06% |

Seed ranges use the minimum and maximum of three seed means, averaging donors within seed. Mean top-1 across all conditions changed from 70.90% to 92.43% on donor 8, 79.77% to 93.20% on donor 10 and 63.37% to 81.92% on donor 2. The 45 pairs reuse three parent sections. Across the 27 standard simulations alone, mean top-1 rose from 69.52% to 94.07%. Mean true-pair retention across all conditions rose from 73.39% to 91.89%. Mean wall time fell from 44.66 to 33.66 seconds. The largest PyTorch allocation was 15,260.3 MiB.

For each stress pair, subtract the standard 50% top-1 for the same donor, seed and variant. The paired table records these changes in percentage points and identifies the reference pair. Astrocyte depletion changed mean recovery by +0.63 points for original and +0.49 for corrected INCENT. Tripling the warp changed it by −7.60 and −24.85 points respectively. These contrasts compare each variant against its own standard result.

**Strong-warp limitation.** The correction stayed off on seven warped pairs and reduced top-1 on both others (seed 2, donors 8 and 10, −1.60 and −5.57 points). The only other decline was the standard 50% case on donor 10, seed 2 (−1.59 points). Keep the threshold fixed for these test results.

On donor 2, seed 1, both warped runs retained 0 of 7,463 true pairs despite nonempty masks. Top-1 was zero. The standard and warped targets shared cells, expression and labels. The number of reciprocal anchors was 6,494 in both, but the spatial inlier fraction fell from 80.52% to 29.26%. The majority check therefore kept the original alignment. This is a recovery failure even though the solver finished. The simulations support a benefit on standard crops and astrocyte depletion. They do not establish robustness to strong deformation or accuracy on real sections.

### PASTE2 simulation comparison

All [nine focused PASTE2 runs](paste2_focused_cpu.csv) completed on CPU. Each used the [frozen setting](tuning_results.csv) of `s=0.75` and float64 Euclidean distances on the shared 50 fitting PCs. The true overlap was reserved for scoring. All nine transported the requested mass within 10⁻⁶. Of 132 inner EMD calls, one needed a retry (donor 2, 50% overlap). The first attempt hit 1,000,000 iterations. The [adapter](../src/pilot.py) repeated the solve with a 2,000,000 limit and would have rejected an unresolved warning. The report retains the first warning. We included the successful run.

The table compares the same nine [seed-0 pairs](registration_focused_cuda.csv) with equal weight per pair. Within each overlap level the mean covers three donors. Higher top-1 and lower cFOSCTTM indicate better recovery.

| Overlap | Original INCENT top-1 | Corrected INCENT top-1 | PASTE2 top-1 | Original cFOSCTTM | Corrected cFOSCTTM | PASTE2 cFOSCTTM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 25% | 62.20% | 94.17% | 93.00% | 0.1843 | 0.0206 | 0.0191 |
| 50% | 90.92% | 93.93% | 93.78% | 0.0370 | 0.0235 | 0.0215 |
| 75% | 87.29% | 93.48% | 94.51% | 0.0548 | 0.0197 | 0.0242 |
| All | 80.14% | 93.86% | 93.76% | 0.0920 | 0.0213 | 0.0216 |

Corrected INCENT averaged 0.095 percentage points higher top-1 than PASTE2 using unrounded scores. PASTE2 had higher top-1 on six pairs, including all three at 75% overlap. Corrected INCENT had lower cFOSCTTM on six pairs. Mean top-1 differences (corrected INCENT minus PASTE2) were +0.27 points for donor 8, +1.84 for donor 10 and −1.83 for donor 2. With three parent sections and one seed, these data support no general superiority claim.

PASTE2 took 2 h 37 min in total and peaked at 19,895 MiB process memory. Each worker has 48 GiB and one hour per pair. CPU and CUDA timings use different hardware. These results apply to the fixed-mass PC-cost configuration. They do not establish convergence for automatic overlap estimation or GLM-PCA.

To reproduce the focused comparison, use the existing Phase 4 environment and extracted Phase 5 inputs on the 64 GB workstation.

```bash
git pull --ff-only
source .venv/bin/activate
python -m src.pilot paste2 --focused
```

For the other 36 pairs, use the same environment and settings.

```bash
source .venv/bin/activate
python -m src.pilot paste2 --remaining
```

Repeat the last command after an interruption to run missing pairs. It preserves recorded timeouts. The original remaining report still returns a nonzero exit status because the retries are separate.

### PASTE2 results across all 45 simulations

PASTE2 finished 43/45 pairs within one hour each, including [all nine focused pairs](paste2_focused_cpu.csv) and [34 of the remaining 36](paste2_remaining_cpu.csv). The two timeouts were donor 2 at 25% overlap, seeds 1 and 2. We repeated just these pairs with a three-hour limit and unchanged solver settings. The [two retries](paste2_timeout_retries.csv) finished in 64.7 and 75.7 minutes. All 45 completed plans transported mass 0.75 within 10⁻⁶. Across those plans the adapter recorded 605 inner EMD calls and one additional EMD attempt, the successful retry described above.

The [paired table](paste2_paired.csv) retains both attempts for the two timeouts. The first row below compares all methods on the same 43 cases completed within the original budget. The other rows use the completed PASTE2 score for each pair, including retries. Each pair contributes once per method. Positive top-1 differences in the CSV favor the named INCENT variant. Negative cFOSCTTM differences favor that variant.

| Cases | Original INCENT top-1 | Corrected INCENT top-1 | PASTE2 top-1 | Original cFOSCTTM | Corrected cFOSCTTM | PASTE2 cFOSCTTM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Within one hour, 43 | 72.86% | 88.99% | 94.09% | 0.1279 | 0.0465 | 0.0202 |
| All 45, including retries | 71.35% | 89.18% | 94.11% | 0.1357 | 0.0458 | 0.0202 |
| Standard, all 27 | 69.52% | 94.07% | 94.32% | 0.1446 | 0.0218 | 0.0202 |
| Standard 25%, 9 | 51.40% | 94.38% | 93.76% | 0.2331 | 0.0218 | 0.0200 |
| Standard 50%, 9 | 77.56% | 94.02% | 94.18% | 0.1072 | 0.0240 | 0.0195 |
| Standard 75%, 9 | 79.60% | 93.82% | 95.01% | 0.0933 | 0.0196 | 0.0212 |
| Astrocyte depletion, 9 | 78.20% | 94.51% | 94.23% | 0.1018 | 0.0169 | 0.0179 |
| Strong warp, 9 | 69.97% | 69.17% | 93.38% | 0.1430 | 0.1468 | 0.0223 |

PASTE2 had higher top-1 than corrected INCENT on 32/45 pairs, including all nine strong warps. Its mean advantage was 0.24 percentage points on standard crops and 24.21 points under strong warp, using unrounded scores. Relative to each donor and seed's standard 50% crop, strong warps reduced top-1 by 0.79 points for PASTE2 and 24.85 for corrected INCENT. Astrocyte depletion changed the same scores by +0.06 and +0.49 points.

| Group, 15 pairs each | Original INCENT top-1 | Corrected INCENT top-1 | PASTE2 top-1 |
| --- | ---: | ---: | ---: |
| Donor 8 | 70.90% | 92.43% | 94.25% |
| Donor 10 | 79.77% | 93.20% | 93.71% |
| Donor 2 | 63.37% | 81.92% | 94.37% |
| Seed 0 | 80.98% | 92.06% | 93.48% |
| Seed 1 | 67.76% | 87.07% | 94.53% |
| Seed 2 | 65.29% | 88.42% | 94.33% |

These are descriptive comparisons on three parent sections. Keep the strong-warp failures visible. Preserve the frozen settings for the remaining baselines.

### moscot simulation comparison

Use the existing CPU adapter and the balanced defaults selected in Phase 4. The worker loads each full pair, supplies the shared fitting PCs, and checks the solver's convergence flag before scoring. Use the same 48 GiB and one-hour limits as the initial PASTE2 runs.

```bash
git pull --ff-only
source .venv/bin/activate
python -m src.pilot moscot --focused
```

The initial `merfish_benchmark/moscot_focused_cpu.csv` contains nine `worker_error` records. The command parser treated the internal worker invocation as a new public moscot command. The workers exited before fitting. These attempts provide no recovery scores or evidence about solver convergence. The runner now uses a separate internal worker command.

For this recovery, leave the original CSV in place on Ubuntu. After pulling the fix, run

```bash
source .venv/bin/activate
python -m src.pilot moscot --focused --retry-workers
```

This selects only the original `worker_error` rows and writes `merfish_benchmark/moscot_focused_cpu_retries.csv`. Repeat the same command after an interruption to resume missing retries. Preserve both files. If a worker fails again, the retry report includes its exit code and log path. Review convergence, mass, recovery and resource limits before running the other 36 pairs.

### Donor 11 hemisphere imbalance

Donor 11 provides two single-hemisphere sections (0 and 2) and one bilateral section (1), as identified by the investigator. We kept all 7,545, 14,195 and 7,215 cells in slices 0, 1 and 2 respectively. The [CPU check](donor11_footprints.csv) compares the two single-to-bilateral pairs with a single-to-single reference. These are supplementary comparisons on a previously explored donor, outside tuning and the 26 listed pairs.

| Slices | Unbalanced source / target selected | Balanced source / target selected | Target mask IoU between solvers |
| --- | ---: | ---: | ---: |
| 0 → 1 | 94.27% / 49.68% | 93.85% / 48.69% | 0.758 |
| 2 → 1 | 95.65% / 48.08% | 94.71% / 47.26% | 0.435 |
| 0 → 2 | 89.77% / 92.50% | 90.67% / 92.29% | 0.929 |

![Target masks for each donor 11 pair, showing where balanced and unbalanced coarse alignment agree and disagree](donor11_footprints.png)

Both solvers select about half the bilateral target, yet disagree on many cells for 2 → 1. IoU measures agreement between solvers. Correct hemisphere selection remains unknown without independent anatomical landmarks. The proposed PC correction stayed off in all six runs because fewer than 1% of reciprocal matches agreed spatially. No fine alignment or held-out transfer was scored here.

Run `python -m src.pilot donor11` with the original three sections available locally. The check uses the same fitting genes and footprint detector. Unbalanced FUGW uses `reg_m=1` and `alpha_cluster=1`. Balanced FGW uses `alpha_cluster=0.5` to give equal nominal feature and structure weights under POT's convex weighting convention. The solvers also differ in formulation, so the comparison cannot isolate the marginal penalty alone.

## Reproduce

Start Jupyter in the repository root or `scripts/` using the `incent` environment.

1. **[prepare_data.ipynb](../scripts/prepare_data.ipynb)** exports the [mouse atlas](https://datasets.cellxgene.cziscience.com/fbe9c55e-518b-4bb7-9e1d-00322be93695.h5ad). If `data/BrainAgingSpatialAtlas_MERFISH.h5ad` and the 31 sections in `data/Mouse_brain_MERFISH/` already exist, start at **Phase 1. Prepare the mouse benchmark**. Run through **Verify the benchmark** to rebuild the three tables and check them against the atlas.
2. **[align_synthetic.ipynb](../scripts/align_synthetic.ipynb)** builds and verifies the [45 pairs](simulation_pairs.csv) and the local, Git-ignored `data/merfish_benchmark/simulations.h5`. Run through **Verify all 45 pairs**.
3. In the same notebook, run **Phase 3. Verify the scores before tuning** through **Check held-out transfer and coverage**. If the data already exist, run just the first setup cell and Phase 3. The checks use constructed plans. Leave the historical example disabled.
4. Open **[tune-hyperparameter.ipynb](../scripts/tune-hyperparameter.ipynb)** and **[run-paste2.ipynb](../scripts/run-paste2.ipynb)**. The default cells check the saved table. To regenerate it, install the pilot versions above and set `RERUN = True` in the tuning notebook. Make the STalign and SCAN-IT repositories and RAFT-UP's `src/` importable. The worker also recognizes local checkouts in `data/phase4/{STalign,SCAN-IT,raftup_repo}` and package directories `libs`, `transport-libs` and `moscot-libs` there. Local logs and individual trial records stay under `data/phase4/`.

The [shared loaders](../src/synthesize.py) read source measurements from the original sections. The simulation file stores target measurements once per donor and seed, along with the per-pair IDs and masks.
