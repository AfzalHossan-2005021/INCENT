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

The [PASTE2 checks](../scripts/run-paste2.ipynb) covered all nine fixed masses across the three donors. The overlap estimator timed out on donors 1 and 12 and estimated 1.0 for donor 3. The ten completed runs returned the requested mass with 145 inner EMD solves and zero retries. The previous million-iteration failure did not recur at this size. The full pilot exceeded the memory limit, so large-scale convergence remains unresolved.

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

## Reproduce

Start Jupyter in the repository root or `scripts/` using the `incent` environment.

1. **[prepare_data.ipynb](../scripts/prepare_data.ipynb)** exports the [mouse atlas](https://datasets.cellxgene.cziscience.com/fbe9c55e-518b-4bb7-9e1d-00322be93695.h5ad). If `data/BrainAgingSpatialAtlas_MERFISH.h5ad` and the 31 sections in `data/Mouse_brain_MERFISH/` already exist, start at **Phase 1. Prepare the mouse benchmark**. Run through **Verify the benchmark** to rebuild the three tables and check them against the atlas.
2. **[align_synthetic.ipynb](../scripts/align_synthetic.ipynb)** builds and verifies the [45 pairs](simulation_pairs.csv) and the local, Git-ignored `data/merfish_benchmark/simulations.h5`. Run through **Verify all 45 pairs**.
3. In the same notebook, run **Phase 3. Verify the scores before tuning** through **Check held-out transfer and coverage**. If the data already exist, run just the first setup cell and Phase 3. The checks use constructed plans. Leave the historical example disabled.
4. Open **[tune-hyperparameter.ipynb](../scripts/tune-hyperparameter.ipynb)** and **[run-paste2.ipynb](../scripts/run-paste2.ipynb)**. The default cells check the saved table. To regenerate it, install the pilot versions above and set `RERUN = True` in the tuning notebook. Make the STalign and SCAN-IT repositories and RAFT-UP's `src/` importable. The worker also recognizes local checkouts in `data/phase4/{STalign,SCAN-IT,raftup_repo}` and package directories `libs`, `transport-libs` and `moscot-libs` there. Local logs and individual trial records stay under `data/phase4/`.

The [shared loaders](../src/synthesize.py) read source measurements from the original sections. The simulation file stores target measurements once per donor and seed, along with the per-pair IDs and masks.
