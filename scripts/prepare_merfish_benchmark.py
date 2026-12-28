"""Prepare the mouse brain MERFISH alignment benchmark from the exported atlas sections."""

from itertools import combinations
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SECTIONS = ROOT / "data" / "Mouse_brain_MERFISH"
BENCHMARK_DIR = ROOT / "merfish_benchmark"
SECTION_INVENTORY = BENCHMARK_DIR / "section_inventory.csv"
ALIGNMENT_PAIRS = BENCHMARK_DIR / "alignment_pairs_and_controls.csv"
GENE_SPLIT = BENCHMARK_DIR / "alignment_and_heldout_genes.csv"
TUNING = {1, 12, 3}  # tune-hyperparameter.ipynb
REG_M_HISTORY = {4, 11, 5}  # Previous sensitivity analysis, disclose in the inventory.
GENE_SEED = 42

# Each row groups three single-sided fields (4, 24 and 90 weeks).
# Entries are (donor, slice). See merfish_benchmark/README.md for the selection criteria.
TRIPLETS = [
    ((4, 2), (10, 0), (9, 1)),
    ((7, 1), (10, 2), (6, 2)),
    ((8, 2), (11, 0), (5, 2)),
]


def read_section(path):
    section = ad.read_h5ad(path)
    if section.raw is None or not section.obs_names.is_unique or not section.raw.var_names.is_unique:
        raise ValueError(f"Missing raw data or duplicate IDs in {path.name}")
    return section


def inventory():
    rows, profiles, symbols, seen = {}, {}, None, set()
    for path in sorted(SOURCE_SECTIONS.glob("adata*wk_donor_id_*_slice_[0-9].h5ad")):
        a = read_section(path)
        if any(a.obs[col].nunique(dropna=False) != 1 for col in ("age", "donor_id", "slice")):
            raise ValueError(f"Mixed metadata in {path.name}")
        obs = a.obs.iloc[0]
        age = int(obs["age"].removesuffix("wk"))
        donor, sl = int(obs["donor_id"].split("_")[-1]), int(obs["slice"])
        key = donor, sl
        expected = f"adata{age}wk_donor_id_{donor}_slice_{sl}.h5ad"
        if path.name != expected or key in rows or not seen.isdisjoint(a.obs_names):
            raise ValueError(f"Duplicate cells or inconsistent section {path.name}")
        seen.update(a.obs_names)
        if not np.isfinite(a.obsm["spatial"]).all() or a.obs[["cell_type_annot", "tissue"]].isna().any().any():
            raise ValueError(f"Incomplete coordinates or annotations in {path.name}")
        rows[key] = dict(section=path.stem, age_weeks=age, donor_id=donor, slice_id=sl,
                         split="tuning" if donor in TUNING else "test",
                         prior_reg_m_sweep=donor in REG_M_HISTORY, cells=a.n_obs,
                         source_file=path.relative_to(ROOT).as_posix())
        profiles[key] = a.obs["tissue"].value_counts(normalize=True)
        names = a.raw.var["feature_name"].astype(str)
        if symbols is None:
            symbols = names.sort_index()
        else:
            symbols = symbols.loc[symbols.index.intersection(names.index)]
            if not symbols.equals(names.loc[symbols.index]):
                raise ValueError(f"Inconsistent gene symbols in {path.name}")
    if len(rows) != 31 or len(seen) != 378918 or len(symbols) != 374:
        raise ValueError("Expected 31 original sections, 378918 cells and 374 shared genes. "
                         "Run the mouse extraction in scripts/prepare_data.ipynb first.")
    return rows, pd.DataFrame(profiles).fillna(0), symbols


def build_pairs(rows, profiles):
    pairs, controls = [], {}

    def similarity(a, b):
        return float(np.minimum(profiles[a], profiles[b]).sum())

    def add(pair_id, kind, a, b):
        x, y = rows[a], rows[b]
        if x["split"] != "test" or y["split"] != "test":
            raise ValueError(f"Tuning section in {pair_id}")
        pairs.append(dict(pair_id=pair_id, kind=kind, section_a=x["section"], section_b=y["section"],
                          age_a=x["age_weeks"], age_b=y["age_weeks"],
                          donor_a=a[0], donor_b=b[0], tissue_similarity=round(similarity(a, b), 6)))
        return pairs[-1]

    # Retain the nine original within-donor comparisons in run_moscot.ipynb.
    for donor in (4, 10, 5):
        for i, j in combinations(range(3), 2):
            add(f"W{donor}-{i}{j}", "within_age", (donor, i), (donor, j))

    # Match each endpoint independently. A reciprocal control is run only once.
    for triplet in TRIPLETS:
        for a in triplet:
            candidates = [k for k in sorted(rows) if k[0] != a[0] and rows[k]["split"] == "test"
                          and rows[a]["age_weeks"] == rows[k]["age_weeks"]]
            b = max(candidates, key=lambda k: similarity(a, k))
            left, right = sorted((a, b))
            cid = f"C{left[0]}s{left[1]}-{right[0]}s{right[1]}"
            if cid not in controls.values():
                add(cid, "control", left, right)
            controls[a] = cid

    for i, j in combinations(range(3), 2):
        for n, triplet in enumerate(TRIPLETS, 1):
            a, b = triplet[i], triplet[j]
            contrast = rows[a]["age_weeks"], rows[b]["age_weeks"]
            if contrast not in [(4, 24), (4, 90), (24, 90)] or similarity(a, b) < 0.8:
                raise ValueError(f"Check the anatomical match for {a} and {b}")
            pair = add(f"X{contrast[0]}-{contrast[1]}-{n}", "cross_age", a, b)
            pair.update(control_a=controls[a], control_b=controls[b])
    return pd.DataFrame(pairs)


def split_genes(symbols):
    """Reserve 20% of the sorted shared genes before normalization or PCA."""
    rng = np.random.default_rng(GENE_SEED)
    heldout = rng.choice(symbols.index, size=round(0.2 * len(symbols)), replace=False)
    return pd.DataFrame({"gene_id": symbols.index,
                         "split": np.where(symbols.index.isin(heldout), "heldout", "fit"),
                         "symbol": symbols.to_numpy()})


def load_counts(section, split="fit"):
    """Return one gene split. Only the fitting data include coordinates and cell-type labels."""
    if split not in ("fit", "heldout"):
        raise ValueError("Choose 'fit' or 'heldout'.")
    sections = pd.read_csv(SECTION_INVENTORY, index_col="section")
    genes = pd.read_csv(GENE_SPLIT)
    ids = genes.loc[genes.split == split, "gene_id"]
    source = read_section(ROOT / sections.at[section, "source_file"])
    var = source.raw.var.loc[ids, ["feature_name"]].copy()
    counts = source.raw.X[:, source.raw.var_names.get_indexer(ids)].tocsr()
    result = ad.AnnData(X=counts, obs=pd.DataFrame(index=source.obs_names.copy()), var=var)
    if split == "fit":
        if (counts.sum(axis=1) == 0).any():
            raise ValueError(f"Zero-count fit cell in {section}")
        result.obs["cell_type_annot"] = source.obs["cell_type_annot"].copy()
        result.obsm["spatial"] = source.obsm["spatial"].copy()
    return result


def _pair_counts(pair_id, split):
    pair = pd.read_csv(ALIGNMENT_PAIRS, index_col="pair_id").loc[pair_id]
    return load_counts(pair.section_a, split), load_counts(pair.section_b, split)


def load_heldout_pair(pair_id):
    """Return raw evaluation counts in the same cell order as load_pair."""
    return _pair_counts(pair_id, "heldout")


def load_pair(pair_id):
    """Return fit-only AnnData copies with log-normalized X and a joint 50-PC embedding."""
    from sklearn.decomposition import PCA

    slices = _pair_counts(pair_id, "fit")
    if not slices[0].var_names.equals(slices[1].var_names):
        raise ValueError("Mismatched fit gene order")
    for a in slices:
        a.layers["counts"] = a.X.copy()
        counts = a.X.toarray().astype(np.float64)
        a.X = np.log1p(counts * (1e4 / counts.sum(axis=1, keepdims=True))).astype(np.float32)
    pcs = PCA(n_components=50, svd_solver="full").fit_transform(np.vstack([a.X for a in slices]))
    slices[0].obsm["X_pca"], slices[1].obsm["X_pca"] = np.split(pcs, [slices[0].n_obs])
    return slices


def main():
    BENCHMARK_DIR.mkdir(exist_ok=True)
    rows, profiles, symbols = inventory()
    pairs = build_pairs(rows, profiles)
    genes = split_genes(symbols)
    sections = pd.DataFrame(rows.values()).sort_values(["age_weeks", "donor_id", "slice_id"])
    for path, frame in [(SECTION_INVENTORY, sections), (GENE_SPLIT, genes), (ALIGNMENT_PAIRS, pairs)]:
        frame.to_csv(path, index=False, lineterminator="\n")
    print(f"{len(rows)} sections, {sections.cells.sum()} cells")
    print(pairs.kind.value_counts().to_dict(), genes.split.value_counts().to_dict())


if __name__ == "__main__":
    main()
