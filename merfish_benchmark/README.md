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

## Reproduce

Start Jupyter in the repository root or `scripts/` using the `incent` environment. Run the two notebooks in order.

1. **[prepare_data.ipynb](../scripts/prepare_data.ipynb)** exports the [mouse atlas](https://datasets.cellxgene.cziscience.com/fbe9c55e-518b-4bb7-9e1d-00322be93695.h5ad). If `data/BrainAgingSpatialAtlas_MERFISH.h5ad` and the 31 sections in `data/Mouse_brain_MERFISH/` already exist, start at **Phase 1. Prepare the mouse benchmark**. Run through **Verify the benchmark** to rebuild the three tables and check them against the atlas.
2. **[align_synthetic.ipynb](../scripts/align_synthetic.ipynb)** builds and verifies the [45 pairs](simulation_pairs.csv) and the local, Git-ignored `data/merfish_benchmark/simulations.h5`. Run through **Verify all 45 pairs**.
3. In the same notebook, run **Phase 3. Verify the scores before tuning** through **Check held-out transfer and coverage**. If the data already exist, run just the first setup cell and Phase 3. The checks use constructed plans. Leave the historical example disabled.

The [shared loaders](../src/synthesize.py) read source measurements from the original sections. The simulation file stores target measurements once per donor and seed, along with the per-pair IDs and masks.
