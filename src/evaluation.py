"""
Alignment scores for plans with source cells in rows and target cells in columns.

Simulations: foscttm(pi, truth) measures bidirectional match recovery.
footprint_scores(footprint, truth) compares the predicted masks with surviving
matches and the original crop windows. Load truth only after alignment.

Real pairs: score_heldout_pair measures transfer on reserved genes, first on
each method's mapped cells and then on the intersection across methods.

The legacy wrappers retain label transfer, fitting-gene expression and
objective costs for diagnostics. These depend on inputs used for fitting.
"""

from __future__ import annotations

import time
import tracemalloc
from typing import Callable, Dict, Optional, Tuple, Union

import numpy as np
import scipy.sparse as sp
import torch

from .core import (
    calculate_cell_type_mismatch,
    calculate_gene_expression_cosine_distance,
    calculate_neighborhood_dissimilarity,
)
from .utils import select_backend


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _dense(X) -> np.ndarray:
    return np.asarray(X.toarray() if sp.issparse(X) else X, dtype=np.float64)


def _extract_gt_indices(slc) -> Optional[np.ndarray]:
    """Extract ground-truth source indices from a simulate_adjacent_slice output."""
    try:
        return np.asarray(
            slc.uns["self_alignment_test"]["adjacent_simulation"]["dropout_kept_positions"],
            dtype=np.int64,
        )
    except (KeyError, TypeError):
        return None


def _relative_improvement(initial: float, final: float) -> float:
    if initial == 0.0:
        return 0.0 if final == 0.0 else float("nan")
    return (initial - final) / initial * 100.0


def _print_metrics(results: Dict, W: int = 82) -> None:
    """Formatted console report separating primary from supplementary metrics."""

    def _row(label, value, note=""):
        if value is None:
            return f"  {label:<44} {'N/A':<10} {note}"
        return f"  {label:<44} {value:<10.4f} {note}"

    sep = "─" * W
    print()
    print("=" * W)
    print(f"{'ALIGNMENT QUALITY METRICS':^{W}}")
    print("=" * W)

    if results.get("foscttm") is not None:
        print("\n  SIMULATION MATCH RECOVERY")
        print(f"  {sep}")
        print(_row("cFOSCTTM (symmetric mean)", results.get("foscttm"), "↓"))
        print(_row("  FOSCTTM  A→B", results.get("foscttm_A_to_B"), "↓"))
        print(_row("  FOSCTTM  B→A", results.get("foscttm_B_to_A"), "↓"))
        print(_row("Top-1 recovery (symmetric mean)", results.get("top1"), "↑"))

    print("\n  SUPPLEMENTARY METRICS")
    print(f"  {sep}")
    print(_row("Label Transfer Accuracy (LTA)", results.get("lta"), "↑"))
    if results.get("expr_corr") is not None:
        print(_row("Expression Transfer Correlation", results.get("expr_corr"), "↑"))

    d = results.get("lta_detail")
    if d:
        print(f"\n  {'LTA detail':}")
        print(f"  {sep}")
        print(f"  {'cells evaluated':<44} {d['n_evaluated']}")
        print(f"  {'cells correct':<44} {d['n_correct']}")
        print(f"  {'cells skipped (low mass)':<44} {d['n_skipped_low_mass']}")

    for label, k_init, k_fin, direction, lower_is_better in [
        ("Neighbourhood Dissimilarity (JSD)",
         "initial_obj_neighbor", "final_obj_neighbor", "↓", True),
        ("Gene Expression Dissimilarity (Cos)",
         "initial_obj_gene", "final_obj_gene", "↓", True),
        ("Cell-type Correspondence, soft (%)",
         "initial_cell_type_match", "final_cell_type_match", "↑", False),
    ]:
        v0 = results.get(k_init)
        v1 = results.get(k_fin)
        if v0 is None or v1 is None:
            print(f"  {label:<44} N/A")
            continue
        scale = 100.0 if "cell_type" in k_init else 1.0
        imp = _relative_improvement(v0, v1) if lower_is_better else -_relative_improvement(v0, v1)
        print(f"  {label:<44} {v0*scale:.4f} → {v1*scale:.4f}  ({imp:+.1f}%)  {direction}")

    print("=" * W)
    print()


# ─────────────────────────────────────────────────────────────────────────────
# SUPPLEMENTARY — Label Transfer Accuracy
# ─────────────────────────────────────────────────────────────────────────────

def label_transfer_accuracy(
    pi: np.ndarray,
    labels_A: np.ndarray,
    labels_B: np.ndarray,
    mass_threshold: float = 0.0,
) -> Tuple[float, Dict]:
    """
    Label Transfer Accuracy (LTA).

    For each source cell i the predicted target is j* = argmax_j Pi[i, j].
    LTA = fraction of source cells for which label_A[i] == label_B[j*].

    Parameters
    ----------
    pi : ndarray, shape (n_A, n_B)
    labels_A, labels_B : array-like
    mass_threshold : float in [0, 1)
        Skip source cells whose row mass is below (mass_threshold * mean_row_mass).
        Zero-mass rows are always excluded regardless of this value.

    Returns
    -------
    lta : float — accuracy in [0, 1], higher is better.
    detail : dict — n_evaluated, n_correct, n_skipped_low_mass, per_cell_correct.
    """
    pi = np.asarray(pi, dtype=np.float64)
    labels_A = np.asarray(labels_A)
    labels_B = np.asarray(labels_B)

    row_masses = pi.sum(axis=1)
    active = row_masses > 0.0
    if mass_threshold > 0.0:
        mean_mass = row_masses.mean()
        active &= row_masses >= mass_threshold * mean_mass

    n_active = int(active.sum())
    if n_active == 0:
        return 0.0, {
            "n_evaluated": 0,
            "n_correct": 0,
            "n_skipped_low_mass": pi.shape[0],
            "per_cell_correct": np.array([], dtype=bool),
        }

    predicted_targets = np.argmax(pi[active], axis=1)
    correct = labels_A[active] == labels_B[predicted_targets]
    return float(correct.mean()), {
        "n_evaluated": n_active,
        "n_correct": int(correct.sum()),
        "n_skipped_low_mass": int((~active).sum()),
        "per_cell_correct": correct,
    }


# ─────────────────────────────────────────────────────────────────────────────
# MATCH RECOVERY AND FOOTPRINT ACCURACY
# ─────────────────────────────────────────────────────────────────────────────

def _checked_plan(pi):
    """Accept dense or sparse plans without making a full float64 copy."""
    pi = pi.tocsr() if sp.issparse(pi) else np.asarray(pi)
    if pi.ndim != 2 or min(pi.shape) == 0:
        raise ValueError("Expected a nonempty source-by-target plan.")
    values = pi.data if sp.issparse(pi) else pi
    if not (values.min(initial=0) >= 0 and np.isfinite(values.max(initial=0))):
        raise ValueError("Transport weights must be finite and nonnegative.")
    return pi


def _match_indices(truth, shape):
    """Validate reciprocal maps, retaining the original shuffled positions."""
    n_a, n_b = shape
    if isinstance(truth, dict):
        ab = np.asarray(truth["source_to_target"])
        ba = np.asarray(truth["target_to_source"])
        if ab.shape != (n_a,) or ba.shape != (n_b,):
            raise ValueError("Match maps must cover both sides of the plan.")
    else:
        # Older simulate_adjacent_slice outputs put births after all survivors.
        ab = None
        ba = np.asarray(truth)
        if ba.ndim != 1 or ba.size > n_b:
            raise ValueError("Invalid target-to-source map length.")
    if ba.dtype.kind not in "iu" or (ba < -1).any() or (ba >= n_a).any():
        raise ValueError("Invalid target-to-source indices.")
    j = np.flatnonzero(ba >= 0)
    i = ba[j]
    if len(np.unique(i)) != len(i):
        raise ValueError("Each source can have only one true partner.")
    if ab is not None:
        inverse = np.full(n_a, -1, dtype=int)
        inverse[i] = j
        if ab.dtype.kind not in "iu" or not np.array_equal(ab, inverse):
            raise ValueError("Match maps are not reciprocal.")
    return i, j


def _rank_matches(plan, rows, partners, chunk_size):
    if not len(rows):
        return float("nan"), float("nan")
    ranks = hits = 0
    for start in range(0, len(rows), chunk_size):
        idx = slice(start, start + chunk_size)
        block = plan[rows[idx], :]
        if sp.issparse(block):
            block = block.toarray()
        weight = block[np.arange(len(block)), partners[idx]]
        higher = (block > weight[:, None]).sum(axis=1)
        tied = (block == weight[:, None]).sum(axis=1) - 1
        ranks += (higher + 0.5 * tied).sum()
        hits += np.count_nonzero((weight > 0) & (higher == 0) & (tied == 0))
    return float(ranks / (len(rows) * max(plan.shape[1] - 1, 1))), hits / len(rows)


def foscttm(pi, gt_src_indices, chunk_size: int = 512) -> dict:
    """Score a source-by-target plan against load_simulation_truth output.

    Also accepts the legacy target-to-source index vector. Only cells with
    known partners are queries. Every opposing cell is a candidate, including
    unmatched cells. Midranks give 0.5 for a flat row. Strict top-1 requires
    a unique positive maximum. Ties and abstentions count as misses.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive.")
    pi = _checked_plan(pi)
    i, j = _match_indices(gt_src_indices, pi.shape)
    ab, hits_ab = _rank_matches(pi, i, j, chunk_size)
    ba, hits_ba = _rank_matches(pi.T, j, i, chunk_size)
    return {
        "n_matched": len(i),
        "foscttm": (ab + ba) / 2,
        "foscttm_A_to_B": ab, "foscttm_B_to_A": ba,
        "top1": (hits_ab + hits_ba) / 2,
        "top1_A_to_B": hits_ab, "top1_B_to_A": hits_ba,
    }


def footprint_scores(footprint, truth):
    """Score the original, pre-fallback masks returned by hierarchical_pairwise_align."""
    scores = {key: footprint[key] for key in ("empty", "coarse_fallback", "skipped")}
    for side in ("source", "target"):
        mask = footprint[side]
        if mask is None:
            continue  # No footprint was estimated. Never infer one from the plan.
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != truth[side + "_overlap"].shape:
            raise ValueError(f"Wrong {side} footprint shape.")
        for kind in ("overlap", "geometry"):
            expected = truth[side + "_" + kind]
            predicted = mask
            if side == "target" and kind == "geometry":
                real = truth["target_ids"] != ""
                predicted, expected = predicted[real], expected[real]
            tp = np.count_nonzero(predicted & expected)
            prefix = f"{side}_{kind}_"
            scores[prefix + "precision"] = tp / max(np.count_nonzero(predicted), 1)
            scores[prefix + "recall"] = tp / max(np.count_nonzero(expected), 1)
            scores[prefix + "iou"] = tp / max(np.count_nonzero(predicted | expected), 1)
    return scores


# ─────────────────────────────────────────────────────────────────────────────
# EXPRESSION TRANSFER
# ─────────────────────────────────────────────────────────────────────────────

def _transfer(pi, source):
    """Predict all target rows once, retaining zero-count cells with positive mass."""
    mass = np.asarray(pi.sum(axis=0, dtype=np.float64)).ravel()
    mapped = mass > 0
    predicted = pi.T @ source
    np.divide(predicted, mass[:, None], out=predicted, where=mapped[:, None])
    return predicted, mapped


def _transfer_corr(predicted, measured, mapped, max_genes=None):
    n = int(mapped.sum())
    if n < 3:
        return {"expr_corr": float("nan"), "n_genes": 0, "n_scored": n}

    actual, pred = measured[mapped], predicted[mapped]
    if max_genes is not None and measured.shape[1] > max_genes:
        keep = np.argsort(actual.var(axis=0))[::-1][:max_genes]
        actual, pred = actual[:, keep], pred[:, keep]

    corrs = []
    for b, p in zip(actual.T, pred.T):
        if b.std() > 1e-12 and p.std() > 1e-12:
            corrs.append(float(np.corrcoef(b, p)[0, 1]))
    return {"expr_corr": float(np.mean(corrs)) if corrs else float("nan"),
            "n_genes": len(corrs), "n_scored": n}


def expression_transfer_corr(pi, expr_source, expr_target, *, max_genes: int = 2000) -> dict:
    """Mean per-gene Pearson correlation for source-to-target transfer."""
    predicted, mapped = _transfer(_checked_plan(pi), _dense(expr_source))
    return _transfer_corr(predicted, _dense(expr_target), mapped, max_genes)


def score_heldout_pair(pair_id, plans, *, subset=False):
    """Score completed alignments on the same pair without refitting.

    plans maps a method name to (plan, source_obs_names, target_obs_names)
    in the exact row and column order used for alignment. Supply all successful
    methods together. Use the same subset flag as load_pair.
    Returns one record per method and support ('mapped'
    or 'common'). Coverage refers to the recipient cells in each direction.
    """
    from .synthesize import load_heldout_pair

    if not plans:
        raise ValueError("Provide at least one completed alignment.")
    a, b = load_heldout_pair(pair_id, subset=subset)
    if not a.var_names.equals(b.var_names):
        raise ValueError("Held-out gene order differs between sections.")
    x, y = _dense(a.X), _dense(b.X)
    predictions = {}
    for name, (pi, ids_a, ids_b) in plans.items():
        if not np.array_equal(ids_a, a.obs_names) or not np.array_equal(ids_b, b.obs_names):
            raise ValueError(f"{pair_id} {name}: cell order differs from held-out counts.")
        pi = _checked_plan(pi)
        if pi.shape != (len(x), len(y)):
            raise ValueError(f"{pair_id} {name}: plan shape differs from cell counts.")
        predictions[name] = (_transfer(pi, x), _transfer(pi.T, y))

    # Restrict only the recipients for scoring. Trimming the plan itself would
    # change the predicted expression and could leave new zero-mass rows.
    common = [np.logical_and.reduce([p[k][1] for p in predictions.values()]) for k in (0, 1)]
    rows = []
    for name, directions in predictions.items():
        for support in ("mapped", "common"):
            row = dict(pair_id=pair_id, method=name, support=support)
            for k, (suffix, measured) in enumerate((("A_to_B", y), ("B_to_A", x))):
                pred, mapped = directions[k]
                mask = common[k] if support == "common" else mapped
                scores = _transfer_corr(pred, measured, mask)
                scores["coverage"] = float(mask.mean())
                row.update({f"{metric}_{suffix}": value for metric, value in scores.items()})
            for metric in ("expr_corr", "coverage"):
                row[metric] = (row[metric + "_A_to_B"] + row[metric + "_B_to_A"]) / 2
            rows.append(row)
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# SUPPLEMENTARY — components of INCENT's objective
# ─────────────────────────────────────────────────────────────────────────────
# These three functions operate on the full Pi matrix via element-wise
# multiplication with a pre-computed distance/mismatch matrix.  Because INCENT
# directly minimises these quantities, using them as evaluation metrics
# introduces systematic bias favouring INCENT over baselines.  Retain for
# internal diagnostics and supplementary material only.

def calculate_neighborhood_dissimilarity_cost(
    js_dist_neighborhood: np.ndarray, pi: np.ndarray
) -> float:
    """Weighted JSD neighbourhood dissimilarity (SUPPLEMENTARY ONLY)."""
    return float(np.sum(js_dist_neighborhood * pi))


def calculate_gene_expression_dissimilarity(
    cosine_dist_gene_expr: np.ndarray, pi: np.ndarray
) -> float:
    """Weighted cosine gene-expression dissimilarity (SUPPLEMENTARY ONLY)."""
    return float(np.sum(cosine_dist_gene_expr * pi))


def cell_type_matching(cell_type_mismatch: np.ndarray, pi_mat: np.ndarray) -> float:
    """
    Soft cell-type correspondence fraction (SUPPLEMENTARY ONLY).

    Returns the fraction of transported mass landing on same-type target cells.
    """
    total_mass = float(np.sum(pi_mat))
    if total_mass <= 0.0:
        return 0.0
    return float(np.sum((1.0 - cell_type_mismatch) * pi_mat)) / total_mass


# ─────────────────────────────────────────────────────────────────────────────
# SCALABILITY
# ─────────────────────────────────────────────────────────────────────────────

def benchmark_method(fn: Callable, *args, **kwargs) -> Tuple:
    """
    Measure wall-clock time and peak Python heap memory for any callable.

    Usage: result, perf = benchmark_method(incent.pairwise_align, sliceA, sliceB)
    Returns (result, {'wall_time_s': float, 'peak_memory_mb': float}).
    Does not capture GPU memory; use torch.cuda.max_memory_allocated() separately.
    """
    tracemalloc.start()
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    wall = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, {"wall_time_s": wall, "peak_memory_mb": peak_bytes / (1024.0 ** 2)}


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ENTRY POINT 1 — convenience wrapper
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_alignment(
    pi: np.ndarray,
    sliceA,
    sliceB,
    *,
    label_key: str = "cell_type_annot",
    sim_axis: int = 0,
    mass_threshold: float = 0.0,
    gt_src_indices: Optional[Union[np.ndarray, dict]] = None,
    include_expression: bool = True,
    foscttm_chunk_size: int = 512,
) -> dict:
    """
    Run legacy diagnostics and simulated match recovery on an aligned pair.
    For real benchmark pairs use score_heldout_pair after alignment.

    pi has shape (n_A, n_B) as returned by hierarchical_pairwise_align(sliceA, sliceB).
    sim_axis indicates which slice is the simulated one (0 = sliceA, 1 = sliceB); pi
    is internally oriented to rows=sim, cols=reference before LTA and expression.
    FOSCTTM receives the transposed plan (n_ref, n_sim).

    FOSCTTM ground-truth indices are auto-extracted from the simulated slice's .uns
    when produced by simulate_adjacent_slice; pass gt_src_indices to override.

    Parameters
    ----------
    pi : ndarray, shape (n_A, n_B)
    sliceA, sliceB : AnnData
    label_key : str     — obs column for cell-type labels (also tries label_key + '_clean').
    sim_axis : int      — 0 if sliceA is the simulated slice, 1 if sliceB is.
    mass_threshold : float — LTA: skip source cells below this fraction of mean mass.
    gt_src_indices : index vector or load_simulation_truth output (use sim_axis=1
        for the source-by-target benchmark plan).
    include_expression : bool — whether to compute expression_transfer_corr.
    foscttm_chunk_size : int — memory chunk for FOSCTTM inner loops.

    Returns
    -------
    dict with keys:
        lta, lta_detail                             Label Transfer Accuracy.
        foscttm, foscttm_A_to_B, foscttm_B_to_A   FOSCTTM (None if no gt available).
        neg_foscttm                                 1 − foscttm; higher is better; used as
                                                    the weight-selection objective.
        expr_corr                                   Expression correlation (if requested).
    """
    pi = np.asarray(pi, dtype=np.float64)

    # Orient so that rows = sim, cols = reference
    pi_oriented = pi.T if sim_axis == 1 else pi
    sim_slice = sliceA if sim_axis == 0 else sliceB
    par_slice = sliceB if sim_axis == 0 else sliceA

    out: dict = {}

    # ── LTA ──────────────────────────────────────────────────────────────────
    clean_key = label_key + "_clean"
    col_sim = (clean_key if clean_key in sim_slice.obs.columns
               else label_key if label_key in sim_slice.obs.columns else None)
    col_par = (clean_key if clean_key in par_slice.obs.columns
               else label_key if label_key in par_slice.obs.columns else None)
    if col_sim is not None and col_par is not None:
        lta_val, lta_detail = label_transfer_accuracy(
            pi_oriented,
            sim_slice.obs[col_sim].astype(str).to_numpy(),
            par_slice.obs[col_par].astype(str).to_numpy(),
            mass_threshold=mass_threshold,
        )
        out["lta"] = lta_val
        out["lta_detail"] = lta_detail
    else:
        out["lta"] = None
        out["lta_detail"] = None

    # ── FOSCTTM ──────────────────────────────────────────────────────────────
    # Expects pi of shape (n_ref, n_sim); gt_src_indices[j] = ref-row for sim cell j.
    if gt_src_indices is None:
        gt_arr = _extract_gt_indices(sim_slice)
    else:
        gt_arr = gt_src_indices

    if gt_arr is not None:
        f = foscttm(pi_oriented.T, gt_arr, chunk_size=foscttm_chunk_size)
        out.update(f)
        # neg_foscttm = 1 - foscttm: converts FOSCTTM to a higher-is-better score
        # suitable for use as the weight-selection objective (select_alignment_weights).
        out["neg_foscttm"] = float(1.0 - f["foscttm"])
    else:
        out["foscttm"] = None
        out["foscttm_A_to_B"] = None
        out["foscttm_B_to_A"] = None
        out["neg_foscttm"] = None

    # ── Expression transfer correlation ───────────────────────────────────────
    if include_expression:
        ec = expression_transfer_corr(pi_oriented, sim_slice.X, par_slice.X)
        out["expr_corr"] = ec["expr_corr"]

    return out


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ENTRY POINT 2 — full battery with supplementary metrics
# ─────────────────────────────────────────────────────────────────────────────

def calculate_performance_metrics(
    final_pi: np.ndarray,
    init_pi: Optional[np.ndarray] = None,
    js_dist_neighborhood: Optional[np.ndarray] = None,
    cosine_dist_gene_expr: Optional[np.ndarray] = None,
    cell_type_mismatch: Optional[np.ndarray] = None,
    sliceA=None,
    sliceB=None,
    use_rep: Optional[str] = None,
    radius: float = 100.0,
    use_gpu: bool = True,
    mass_threshold: float = 0.0,
    gt_src_indices: Optional[Union[np.ndarray, dict]] = None,
    foscttm_chunk_size: int = 512,
) -> Dict:
    """
    Compute all alignment quality metrics for INCENT benchmarking.

    Convention: pi has shape (n_A, n_B) with sliceA = reference/parent (rows)
    and sliceB = simulated (cols).  FOSCTTM ground-truth indices are auto-extracted
    from sliceB.uns when sliceB was produced by simulate_adjacent_slice.

    SIMULATION metrics:
        'top1', 'top1_A_to_B', 'top1_B_to_A'
        'foscttm', 'foscttm_A_to_B', 'foscttm_B_to_A'  (None if no gt available)

    SUPPLEMENTARY diagnostics:
        'lta', 'lta_detail'
        'initial_obj_neighbor', 'final_obj_neighbor'
        'initial_obj_gene', 'final_obj_gene'
        'initial_cell_type_match', 'final_cell_type_match'

    Parameters
    ----------
    final_pi : ndarray, shape (n_A, n_B)
    init_pi : ndarray or None — baseline plan for supplementary before/after comparison.
    js_dist_neighborhood : ndarray or None — computed from sliceA/B if None.
    cosine_dist_gene_expr : ndarray or None — computed from sliceA/B if None.
    cell_type_mismatch : ndarray or None — computed from sliceA/B if None.
    sliceA, sliceB : AnnData or None — required when any distance matrix must be computed.
    use_rep : str or None — obsm key for gene-expression features.
    radius : float — neighbourhood radius for JSD computation.
    use_gpu : bool
    mass_threshold : float — LTA mass threshold.
    gt_src_indices : index vector or load_simulation_truth output.
    foscttm_chunk_size : int
    """
    final_pi = np.asarray(final_pi, dtype=np.float64)
    init_pi = (np.ones(final_pi.shape, dtype=np.float64) / float(final_pi.size)
               if init_pi is None else np.asarray(init_pi, dtype=np.float64))

    # ── Supplementary distance matrices ───────────────────────────────────────
    if js_dist_neighborhood is None:
        if sliceA is None or sliceB is None:
            raise ValueError(
                "sliceA and sliceB must be provided to compute js_dist_neighborhood.")
        _, nx = select_backend(use_gpu=use_gpu, gpu_verbose=False)
        js_dist_neighborhood = calculate_neighborhood_dissimilarity(
            sliceA, sliceB, radius, nx=nx, data_type=np.float32, eps=1e-6)
        if isinstance(js_dist_neighborhood, torch.Tensor):
            js_dist_neighborhood = js_dist_neighborhood.detach().cpu().numpy()
    js_dist_neighborhood = np.asarray(js_dist_neighborhood, dtype=np.float64)

    if cosine_dist_gene_expr is None:
        if sliceA is None or sliceB is None:
            raise ValueError(
                "sliceA and sliceB must be provided to compute cosine_dist_gene_expr.")
        cosine_dist_gene_expr = calculate_gene_expression_cosine_distance(
            sliceA, sliceB, use_rep)
    cosine_dist_gene_expr = np.asarray(cosine_dist_gene_expr, dtype=np.float64)

    if cell_type_mismatch is None:
        if sliceA is None or sliceB is None:
            raise ValueError(
                "sliceA and sliceB must be provided to compute cell_type_mismatch.")
        cell_type_mismatch = calculate_cell_type_mismatch(sliceA, sliceB)
    cell_type_mismatch = np.asarray(cell_type_mismatch, dtype=np.float64)

    results: Dict = {}

    # ── SUPPLEMENTARY: LTA ────────────────────────────────────────────────────
    if (sliceA is not None and sliceB is not None
            and "cell_type_annot" in sliceA.obs.columns
            and "cell_type_annot" in sliceB.obs.columns):
        lta_val, lta_detail = label_transfer_accuracy(
            final_pi,
            sliceA.obs["cell_type_annot"].values,
            sliceB.obs["cell_type_annot"].values,
            mass_threshold=mass_threshold,
        )
        results["lta"] = lta_val
        results["lta_detail"] = lta_detail
    else:
        results["lta"] = None
        results["lta_detail"] = None

    # ── PRIMARY: FOSCTTM ──────────────────────────────────────────────────────
    if gt_src_indices is None and sliceB is not None:
        gt_src_indices = _extract_gt_indices(sliceB)

    if gt_src_indices is not None:
        results.update(foscttm(
            final_pi,
            gt_src_indices,
            chunk_size=foscttm_chunk_size,
        ))
    else:
        results["foscttm"] = None
        results["foscttm_A_to_B"] = None
        results["foscttm_B_to_A"] = None

    # ── SUPPLEMENTARY ─────────────────────────────────────────────────────────
    results["initial_obj_neighbor"] = calculate_neighborhood_dissimilarity_cost(
        js_dist_neighborhood, init_pi)
    results["final_obj_neighbor"] = calculate_neighborhood_dissimilarity_cost(
        js_dist_neighborhood, final_pi)
    results["initial_obj_gene"] = calculate_gene_expression_dissimilarity(
        cosine_dist_gene_expr, init_pi)
    results["final_obj_gene"] = calculate_gene_expression_dissimilarity(
        cosine_dist_gene_expr, final_pi)
    results["initial_cell_type_match"] = cell_type_matching(cell_type_mismatch, init_pi)
    results["final_cell_type_match"] = cell_type_matching(cell_type_mismatch, final_pi)

    _print_metrics(results)
    return results
