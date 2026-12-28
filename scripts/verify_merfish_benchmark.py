"""Check the mouse brain alignment benchmark against the original MERFISH atlas."""

import anndata as ad
import numpy as np
import pandas as pd

from prepare_merfish_benchmark import (
    ALIGNMENT_PAIRS, GENE_SPLIT, ROOT, SECTION_INVENTORY, load_counts, load_heldout_pair, load_pair,
)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable the audit checks.")
    sections = pd.read_csv(SECTION_INVENTORY).set_index("section", verify_integrity=True)
    pairs = pd.read_csv(ALIGNMENT_PAIRS).set_index("pair_id", verify_integrity=True)
    genes = pd.read_csv(GENE_SPLIT).set_index("gene_id", verify_integrity=True)
    assert len(sections) == 31 and sections.cells.sum() == 378918
    assert sections.groupby("donor_id").split.nunique().eq(1).all()
    assert set(sections[sections.split == "tuning"].donor_id) == {1, 3, 12}
    assert sections.donor_id.nunique() == 12
    assert genes.split.value_counts().to_dict() == {"fit": 299, "heldout": 75}
    assert pairs.kind.value_counts().to_dict() == {"control": 8, "cross_age": 9, "within_age": 9}
    assert len({tuple(sorted(pair)) for pair in zip(pairs.section_a, pairs.section_b)}) == len(pairs)
    for ages in [(4, 24), (4, 90), (24, 90)]:
        assert ((pairs.age_a == ages[0]) & (pairs.age_b == ages[1])).sum() == 3
    for pid, pair in pairs.iterrows():
        for side in ["a", "b"]:
            name = pair["section_" + side]
            meta = sections.loc[name]
            assert meta.split == "test" and meta.donor_id == pair["donor_" + side], pid
            assert meta.age_weeks == pair["age_" + side], pid
            if pair.kind == "cross_age":
                ctrl = pairs.loc[pair["control_" + side]]
                assert ctrl.kind == "control" and name in (ctrl.section_a, ctrl.section_b), pid
        assert (pair.age_a == pair.age_b) == (pair.kind != "cross_age"), pid
        assert (pair.donor_a == pair.donor_b) == (pair.kind == "within_age"), pid

    atlas = ad.read_h5ad(ROOT / "data/BrainAgingSpatialAtlas_MERFISH.h5ad")
    assert atlas.obs_names.is_unique and set(atlas.raw.var_names) == set(genes.index)
    assert np.array_equal(atlas.raw.var.loc[genes.index, "feature_name"], genes.symbol)
    heldout = np.random.default_rng(42).choice(sorted(genes.index), size=75, replace=False)
    assert set(heldout) == set(genes.index[genes.split == "heldout"])
    seen = set()
    for name, row in sections.iterrows():
        section = ad.read_h5ad(ROOT / row.source_file)
        assert section.n_obs == row.cells and seen.isdisjoint(section.obs_names), name
        seen.update(section.obs_names)
        idx = atlas.obs_names.get_indexer(section.obs_names)
        assert idx.min() >= 0
        assert np.array_equal(atlas.obsm["spatial_coords"][idx], section.obsm["spatial"])
        assert np.array_equal(atlas.raw.var_names, section.raw.var_names)
        assert (atlas.raw.X[idx] != section.raw.X).nnz == 0
        values = section.raw.X.data
        assert np.isfinite(values).all() and (values >= 0).all() and (values == values.round()).all()
        for mode in ("fit", "heldout"):
            split = load_counts(name, mode)
            ids = genes[genes.split == mode].index
            assert split.obs_names.equals(section.obs_names)
            assert split.var_names.equals(ids) and split.raw is None and not split.layers and not split.uns
            expected = section.raw.X[:, section.raw.var_names.get_indexer(ids)]
            assert (split.X != expected).nnz == 0, (name, mode)
            if mode == "fit":
                assert set(split.obs) == {"cell_type_annot"} and set(split.obsm) == {"spatial"}
                assert np.array_equal(section.obsm["spatial"], split.obsm["spatial"])
                assert np.array_equal(section.obs.cell_type_annot, split.obs.cell_type_annot)
            else:
                assert not split.obsm and not len(split.obs.columns)
    assert seen == set(atlas.obs_names)
    for pid in ("W4-01", "X4-24-1", "C10s0-11s0"):
        for obj, scores in zip(load_pair(pid), load_heldout_pair(pid)):
            assert obj.obsm["X_pca"].shape == (obj.n_obs, 50) and np.isfinite(obj.obsm["X_pca"]).all()
            assert obj.n_vars == 299 and scores.n_vars == 75 and scores.obs_names.equals(obj.obs_names)
            assert obj.var_names.intersection(scores.var_names).empty
            np.testing.assert_allclose(np.expm1(obj.X).sum(axis=1), 1e4, rtol=1e-5)
    print("MERFISH benchmark passed. Verified sections, donors, pairs, controls and both gene splits.")


if __name__ == "__main__":
    main()
