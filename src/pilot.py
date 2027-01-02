"""Isolate each solver and keep workstation reruns and simulation tests separate from tuning."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd
import psutil
from scipy import sparse

from . import synthesize, tuning
from .core import hierarchical_pairwise_align
from .evaluation import footprint_scores, foscttm


ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "data" / "phase4"
RESULTS = ROOT / "merfish_benchmark" / "tuning_results.csv"
SETTINGS = {
    "INCENT": [{}, {"alpha": 0.25}, {"beta": 0.25}, {"gamma": 0.25}],
    "PASTE2": [{"s": "estimated"}, {"s": 0.25}, {"s": 0.50}, {"s": 0.75}],
    "moscot": [{}, {"alpha": 0.25}, {"alpha": 0.75}, {"tau_a": 0.9, "tau_b": 0.9}],
    "STalign": [{}, {"epV": 50}, {"init": "mutual_pc"}],
    "RAFT-UP": [{"n_epoch": 100}, {"n_epoch": 100, "rho_s": 412},
                {"n_epoch": 100, "stopthr": 1e-6}],
}
TIME_LIMIT = 240
MEMORY_MIB = 2560
WORKSTATION_RESULTS = RESULTS.with_name("workstation_results.csv")
WORKSTATION_SECONDS = 3600
WORKSTATION_MIB = 48 * 1024
CUDA_METHODS = {"INCENT", "STalign", "RAFT-UP"}


def _paste2(a, b, params, info, cache):
    """Use the shared PC cost and check every EMD solve, including overlap estimation."""
    import ot
    from paste2 import PASTE2, model_selection
    from scipy.spatial.distance import cdist
    from unittest.mock import patch

    for section in (a, b):
        section.X = section.X.astype(np.float64)
        section.obsm["spatial"] = section.obsm["spatial"].astype(np.float64)
    if params.get("cost") == "glmpca":
        # Timing and numerical checks only. The simulated target is not raw counts.
        from paste2.helper import glmpca_distance
        cost = glmpca_distance(a.X, b.X, latent_dim=50, filter=True, verbose=False)
    else:
        if "cost" not in cache:
            cache["cost"] = cdist(a.obsm["X_pca"], b.obsm["X_pca"])
        cost = cache["cost"]
    if cost.dtype != np.float64 or not np.isfinite(cost).all() or cost.min() < 0 or cost.max() <= 0:
        raise ValueError("Invalid PASTE2 feature cost.")
    info.update(cost_min=float(cost.min()), cost_max=float(cost.max()), emd_calls=0, emd_retries=0)
    emd = ot.lp.emd

    def checked_emd(p, q, matrix, **kwargs):
        if matrix.dtype != np.float64 or not np.isfinite(matrix).all():
            raise ValueError("Invalid inner EMD cost.")
        info["emd_calls"] += 1
        plan, log = emd(p, q, matrix, **kwargs)
        if log["warning"] and "numItermax" in log["warning"]:
            info["emd_retries"] += 1
            kwargs["numItermax"] = 2_000_000
            plan, log = emd(p, q, matrix, **kwargs)
        if log["warning"]:
            raise RuntimeError(log["warning"])
        return plan, log

    # Reuse the identical cost for the package's estimator and final alignment.
    with patch.object(ot.lp, "emd", checked_emd), patch.object(model_selection, "glmpca_distance", return_value=cost):
        s = params["s"]
        if s == "estimated":
            info["stage"] = "overlap"
            s = model_selection.select_overlap_fraction(a, b)
        info.update(s=float(s), stage="alignment")
        pi = PASTE2.partial_pairwise_align_given_cost_matrix(a, b, cost, s=s)
    if not np.isclose(pi.sum(), s, atol=1e-6, rtol=0):
        raise ValueError("PASTE2 did not transport the requested mass.")
    return pi


def _moscot(a, b, params, info):
    import anndata as ad
    from moscot.problems.space import AlignmentProblem

    joint = ad.concat({"source": a, "target": b}, label="batch", index_unique="-")
    problem = AlignmentProblem(adata=joint).prepare(batch_key="batch", joint_attr="X_pca")
    solution = problem.solve(**params).solutions[("source", "target")]
    info["converged"] = bool(solution.converged)
    if not info["converged"]:
        raise RuntimeError("moscot reported non-convergence.")
    return np.asarray(solution.transport_matrix)


def _stalign(a, b, params, info):
    from STalign import STalign
    from scipy.spatial import cKDTree
    from .hierarchical import fit_weighted_rigid_transform

    x, y = (np.asarray(s.obsm["spatial"], dtype=np.float64) for s in (a, b))
    if params.get("init") == "mutual_pc":
        # Infer the initial rigid map from reciprocal fit-PC neighbors only.
        u, v = a.obsm["X_pca"], b.obsm["X_pca"]
        j = cKDTree(v).query(u)[1]
        i = np.flatnonzero(cKDTree(u).query(v)[1][j] == np.arange(len(u)))
        rotation, shift = fit_weighted_rigid_transform(x[i], y[j[i]])
        params = dict(L=rotation[::-1, ::-1].copy(), T=shift[::-1].copy(), prefit=False)
    fit = STalign.align_cells(*x.T, *y.T, draw=False, backend="torch",
                              device=info.get("device", "cpu"), **params)
    warped = STalign.transform_points_source_to_target(
        fit["xv"], fit["v"], fit["A"], x[:, ::-1].copy())
    warped = np.asarray(warped.detach().cpu())[:, ::-1]
    # Same row-normalized Gaussian plan as run_stalign.ipynb.
    d, j = cKDTree(y).query(warped, k=8)
    sigma = np.median(d[d > 0]) if (d > 0).any() else 1.0
    info["sigma"] = float(sigma)
    log_w = -0.5 * (d / max(sigma, 1e-6)) ** 2
    w = np.exp(log_w - log_w.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    return sparse.csr_matrix((w.ravel() / len(x), (np.arange(len(x)).repeat(8), j.ravel())),
                             shape=(len(x), len(y)))


def _raftup(a, b, params, info, cache):
    import io
    import re
    from scipy.spatial.distance import cdist
    from raftup import _gene_cost_somde as gene
    from raftup._fsgw_utils_test_sparse import fsgw_mvc_exp_sparse_heap
    from raftup._recoverfull_new_new_knn import recover_full_mapping_knn
    import scanpy as sc

    # The targeted panel has fewer genes than the tutorial's 3,000-gene cutoff.
    # Use all 299 fit genes, already log-normalized by the benchmark loader.
    if "cost" not in cache:
        for section in (a, b):
            sc.pp.scale(section)
            gene.scanit.tl.spatial_graph(section, method="alpha shape", alpha_n_layer=3,
                                         knn_n_neighbors=15)
        cost = gene.iterSliceTrain(a, b, n_h=100, n_epoch=params["n_epoch"], lr=2e-4,
                                   seed=tuning.TUNING_SEED, device=info.get("device", "cpu"))
        cache["cost"] = cost.detach().cpu().numpy()
    cost = cache["cost"]
    x, y = a.obsm["spatial"], b.obsm["spatial"]

    def landmarks(points, rng):
        # Max-min sampling as in the MERFISH routine, without plotting dependencies.
        indices = [rng.integers(len(points))]
        distances = np.full(len(points), np.inf)
        for _ in range(63):
            distances = np.minimum(distances, np.linalg.norm(points - points[indices[-1]], axis=1))
            indices.append(distances.argmax())
        return np.asarray(indices)

    rng = np.random.default_rng(tuning.TUNING_SEED)
    i, j = landmarks(x, rng), landmarks(y, rng)
    small = cost[np.ix_(i, j)]
    cutoff = params.get("rho_s", 206)
    coupling = fsgw_mvc_exp_sparse_heap(
        cdist(x[i], x[i]), cdist(y[j], y[j]), small / small.max(),
        gw_cutoff=cutoff, w_cutoff=0.2, seed=tuning.TUNING_SEED, show_progress=False)
    hard = np.zeros_like(coupling)
    best = np.argmax(coupling, axis=1)
    hard[np.arange(len(i)), best] = coupling.max(axis=1)
    # The pinned recovery function prints its stopping error instead of returning it.
    log = io.StringIO()
    tol = params.get("stopthr", 1e-8)
    with contextlib.redirect_stdout(log):
        pi = recover_full_mapping_knn(cost, x, y, hard, i, j, k1=10, k2=10,
                                      thresh_CGW=206, thresh_CCC=0.4, eps=0.01, stopthr=tol)
    print(log.getvalue(), end="")
    match = re.search(r"Number of iterations in unot: (\d+), final error: (\S+)", log.getvalue())
    if not match:
        raise RuntimeError("Missing RAFT-UP recovery diagnostic.")
    error = float(match[2])
    info.update(recovery_iterations=int(match[1]), recovery_error=error, converged=error <= tol)
    if not info["converged"]:
        raise RuntimeError("RAFT-UP recovery did not meet its tolerance.")
    return pi


def align(method, a, b, params, info, cache):
    """Run an adapter with only observable inputs. No donor IDs or scoring maps."""
    if method == "INCENT":
        output = hierarchical_pairwise_align(
            a, b, use_gpu=info.get("device") == "cuda", return_footprint=True, **params)
        pi, footprint = (None, output) if params.get("footprint_only") else output
        if "refine_footprint" in params:
            cache["footprint"] = footprint
            info.update({k: v for k, v in footprint.items() if k not in ("source", "target")})
        if footprint["empty"] or footprint["coarse_fallback"]:
            raise RuntimeError("Empty footprint or coarse fallback.")
        return pi
    if method == "PASTE2":
        return _paste2(a, b, params, info, cache)
    if method == "moscot":
        return _moscot(a, b, params, info)
    if method == "STalign":
        return _stalign(a, b, params, info)
    if method == "RAFT-UP":
        return _raftup(a, b, params, info, cache)
    raise ValueError(method)


def _solver_status(row):
    """Check live records and the serialized warnings in earlier reports."""
    if row.get("converged") is False:
        return "non_convergence"
    if (row["method"] == "INCENT" and row["status"] == "ok"
            and "numItermax reached before optimality" in str(row.get("warnings", ""))):
        return "iteration_limit"
    return row["status"]


def _mask_scores(masks, truth):
    """Measure both endpoints before ranking. A missed pair loses both directions."""
    result = footprint_scores(masks, truth)
    target = truth["source_to_target"]
    i = np.flatnonzero(target >= 0)
    kept = masks["source"][i] & masks["target"][target[i]]
    result.update(matches=len(i), retained=int(kept.sum()), retention=float(kept.mean()))
    return result


def trial(method, donor, index, full, cache, *, device="cpu", params=None, pair_id=None):
    import torch

    params = SETTINGS[method][index] if params is None else params
    np.random.seed(tuning.TUNING_SEED)
    random.seed(tuning.TUNING_SEED)
    torch.manual_seed(tuning.TUNING_SEED)
    if pair_id is None:
        a, b = tuning.tuning_pair(donor, full=full)
    else:
        a, b = synthesize.load_simulation(pair_id)
    result = dict(method=method, donor=donor, setting=index, parameters=params,
                  full=full, n_source=a.n_obs, n_target=b.n_obs)
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable in the worker.")
        result["device"] = device
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("once")
        try:
            pi = align(method, a, b, params, result, cache)
            if not params.get("footprint_only"):
                mass = float(pi.sum())
                if pi.shape != (a.n_obs, b.n_obs) or not np.isfinite(mass) or mass <= 0:
                    raise ValueError("Invalid plan shape or total mass.")
                result["mass"] = mass
            if params.get("cost") != "glmpca":
                truth = (tuning.tuning_pair(donor, truth=True, full=full) if pair_id is None
                         else synthesize.load_simulation_truth(pair_id))
                if "refine_footprint" in params:
                    result.update(_mask_scores(cache.pop("footprint"), truth))
                if pi is not None:
                    scores = foscttm(pi, truth, chunk_size=128)
                    result.update(top1=scores["top1"], foscttm=scores["foscttm"],
                                  matches=scores["n_matched"])
                    if result["top1"] > result.get("retention", 1) + 1e-12:
                        raise ValueError("Top-1 exceeds the footprint ceiling.")
            result["status"] = "ok"
        except Exception as exc:
            import traceback
            traceback.print_exc()
            result.update(status="error", error=f"{type(exc).__name__}: {exc}")
        result["warnings"] = sorted({str(w.message) for w in caught if not
                                     issubclass(w.category, (DeprecationWarning, FutureWarning, ResourceWarning))})
    result["status"] = _solver_status(result)
    result["seconds"] = round(time.perf_counter() - start, 2)
    if device == "cuda":
        result["torch_peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    return result


def _result_path(method, donor, index, full):
    stage = "full" if full else "reduced"
    return LOCAL / f"{method}-{donor}-{stage}-{index}.json"


def run(method, donor, indices=None, *, full=False, case=None, device="cpu", params=None, pair_id=None):
    """Isolate the solver, cap its resources and retain failures as trial records."""
    if indices is None:
        if full:
            raise ValueError("Specify the selected setting for the full pilot.")
        # Run the expensive overlap estimator last, after all fixed masses.
        indices = [1, 2, 3, 0] if method == "PASTE2" else range(len(SETTINGS[method]))
    pending = list(indices)
    registration = method == "INCENT" and case in ("original", "corrected")
    if pair_id is not None:
        baseline = method in ("PASTE2", "moscot") and case == "frozen"
        if not (registration or baseline) or not full or (donor, pair_id) not in _simulation_pairs():
            raise ValueError("Expected a full simulation test pair.")
    elif donor not in tuning.TUNING_CROPS or (full and donor != tuning.PILOT_DONOR and not registration):
        raise ValueError("Use a tuning donor and reserve the full pilot for donor 12.")
    if not pending or len(set(pending)) != len(pending) or any(
            i not in range(len(SETTINGS[method])) for i in pending):
        raise ValueError("Expected distinct indices from the method's setting grid.")
    if (case is None and (device != "cpu" or params is not None)) or (case and len(pending) != 1):
        raise ValueError("Workstation trials must run separately from the CPU tuning grid.")
    out_dir = LOCAL / "workstation" if case else LOCAL
    out_dir.mkdir(parents=True, exist_ok=True)
    threads = "4" if case and not (registration and device == "cpu") else "2"
    seconds = WORKSTATION_SECONDS if case else TIME_LIMIT
    memory = WORKSTATION_MIB if case else MEMORY_MIB
    env = dict(os.environ, NUMBA_CACHE_DIR=str(LOCAL / "numba"), NUMBA_NUM_THREADS=threads,
               OPENBLAS_NUM_THREADS=threads, MKL_NUM_THREADS=threads,
               OMP_NUM_THREADS=threads, PYTHONHASHSEED=str(tuning.TUNING_SEED), MPLBACKEND="Agg",
               JAX_PLATFORMS="cpu", PYTHONUTF8="1", INCENT_DEVICE=device,
               INCENT_PARAMS=json.dumps(params), INCENT_PAIR_ID=pair_id or "")
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    else:
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    rows = []
    while pending:
        stage = "full" if full else "reduced"
        # A method name (notably "moscot") can also be a public subcommand.
        cmd = [sys.executable, "-m", "src.pilot", "_worker", method, str(donor), stage, *map(str, pending)]
        name = f"{method}-{pair_id or donor}-{case or stage}-" + "_".join(map(str, pending))
        progress = out_dir / f"{name}.jsonl"
        with (out_dir / f"{name}.log").open("a", encoding="utf8") as log, progress.open("w") as out:
            proc = subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=out, stderr=log)
            worker = psutil.Process(proc.pid)
            start, peak, private = time.monotonic(), 0, 0
            launched = start
            written = 0
            reason = ""
            while proc.poll() is None:
                try:
                    mem = worker.memory_info()
                except psutil.NoSuchProcess:
                    break
                if progress.stat().st_size != written:
                    written = progress.stat().st_size
                    start = time.monotonic()
                peak = max(peak, getattr(mem, "peak_wset", mem.rss) / 2**20)
                # On Windows the working set can shrink under paging pressure.
                private = max(private, getattr(mem, "private", 0) / 2**20)
                if max(peak, private) > memory:
                    reason = "memory_limit"
                elif time.monotonic() - start > seconds:
                    reason = "timeout"
                if reason:
                    proc.kill()
                    break
                time.sleep(0.2)
            proc.wait()
        for line in progress.read_text(encoding="utf8").splitlines():
            if not line.startswith("RESULT "):
                continue
            row = json.loads(line[7:])
            if row["setting"] != pending.pop(0):
                raise RuntimeError("Unexpected worker result.")
            rows.append(row)
        if pending:
            index = pending.pop(0)
            rows.append(dict(method=method, donor=donor, setting=index, full=full,
                             parameters=params if params is not None else SETTINGS[method][index],
                             status=reason or "worker_error",
                             peak_mib=round(peak, 1), private_mib=round(private, 1),
                             seconds=round(time.monotonic() - start, 2)))
            if not reason:
                log_path = (out_dir / f"{name}.log").relative_to(ROOT)
                rows[-1]["error"] = f"Worker exited with code {proc.returncode} without a result. See {log_path}"
        if case:
            if pair_id is not None:
                rows[0]["pair_id"] = pair_id
            # Linux exposes current RSS, so include the parent's peak samples.
            rows[0]["peak_mib"] = max(rows[0]["peak_mib"], round(peak, 1))
            rows[0].update(wall_seconds=round(time.monotonic() - launched, 2),
                           device=device, case=case, memory_limit_mib=memory, time_limit_s=seconds)
            return rows
        for row in rows:
            path = _result_path(method, donor, row["setting"], full)
            path.write_text(json.dumps(row, indent=2, allow_nan=False), encoding="utf8")
    return rows


def _read(method, donor, index, full=False):
    path = _result_path(method, donor, index, full)
    row = json.loads(path.read_text(encoding="utf8"))
    expected = dict(method=method, donor=donor, setting=index, full=full,
                    parameters=SETTINGS[method][index])
    if any(row[key] != value for key, value in expected.items()):
        raise ValueError(f"Stale trial in {path}")
    row["status"] = _solver_status(row)
    if row["status"] == "ok":
        if not all(0 <= row[key] <= 1 for key in ("top1", "foscttm")) or row["matches"] <= 0:
            raise ValueError(f"Invalid scores in {path}")
        if not full and (row["n_source"], row["n_target"]) != (tuning.TUNING_SIZE,) * 2:
            raise ValueError(f"Wrong crop size in {path}")
    row["parameters"] = json.dumps(row["parameters"], sort_keys=True)
    row["warnings"] = " | ".join(row.get("warnings", []))
    return row


def reduced_trials(method):
    """Require a record, including explicit failures, for every donor and setting."""
    return pd.DataFrame([_read(method, donor, i) for donor in tuning.TUNING_CROPS
                         for i in range(len(SETTINGS[method]))])


def select_settings(results):
    """Maximize equal-donor top-1. Ties go to the earliest complete setting."""
    records = []
    for method in SETTINGS:
        trials = results[(results.method == method) & ~results.full]
        for index, params in enumerate(SETTINGS[method]):
            group = trials[trials.setting == index]
            if sorted(group.donor) != sorted(tuning.TUNING_CROPS) or not all(
                    json.loads(p) == params for p in group.parameters):
                raise ValueError(f"Missing, duplicate or stale trials for {method} setting {index}")
            ok = group.status == "ok"
            if ok.any() and not group.loc[ok, "top1"].between(0, 1).all():
                raise ValueError("Every completed trial needs a valid top-1 score.")
            records.append(dict(method=method, setting=index, parameters=group.parameters.iloc[0],
                                completed=int(ok.sum()), mean_top1=group.top1.mean() if ok.all() else np.nan))
    grid = pd.DataFrame(records)
    grid["selected"] = False
    winners = grid.dropna(subset=["mean_top1"]).groupby("method").mean_top1.idxmax()
    grid.loc[winners, "selected"] = True
    return grid


def freeze():
    """Publish reduced trials and the single full pilot per selected method together."""
    reduced = pd.concat([reduced_trials(m) for m in SETTINGS], ignore_index=True)
    grid = select_settings(reduced)
    rows = []
    for method in SETTINGS:
        trials = reduced[reduced.method == method].copy()
        choice = grid.loc[(grid.method == method) & grid.selected, "setting"]
        trials["selected"] = trials.setting.isin(choice)
        rows.extend(trials.to_dict("records"))
        if len(choice):
            full = _read(method, tuning.PILOT_DONOR, int(choice.iloc[0]), full=True)
            rows.append(dict(full, selected=True))
    results = pd.DataFrame(rows)
    # A killed worker cannot emit dimensions. Recover them from the input,
    # keeping every score and solver diagnostic missing for interrupted runs.
    for donor, full in results[["donor", "full"]].drop_duplicates().itertuples(index=False):
        sizes = tuning.crop_sizes(donor, full=full)
        keep = (results.donor == donor) & (results.full == full)
        for key, value in sizes.items():
            if results.loc[keep, key].dropna().ne(value).any():
                raise ValueError(f"Unexpected {key} for donor {donor}")
            results.loc[keep, key] = value
    counts = ("n_source", "n_target", "matches", "emd_calls", "emd_retries", "recovery_iterations")
    results = results.astype({k: "Int64" for k in counts if k in results})
    results.to_csv(RESULTS, index=False, lineterminator="\n")
    return results


def _add_packages(method):
    # Each worker sees only its own optional packages. Normal installations also work.
    paths = ["libs", "transport-libs"]
    if method == "moscot":
        paths.insert(0, "moscot-libs")
    elif method == "STalign":
        paths.append("STalign")
    elif method == "RAFT-UP":
        paths.extend(["raftup_repo/src", "SCAN-IT"])
    sys.path[:0] = [str(LOCAL / p) for p in paths if (LOCAL / p).is_dir()]


def _workstation_jobs():
    """Use the original choices without running a new selection or altering the grid."""
    frozen = pd.read_csv(RESULTS)
    full = frozen[frozen.full & frozen.selected]
    if sorted(full.method) != sorted(SETTINGS) or not full.donor.eq(tuning.PILOT_DONOR).all():
        raise ValueError("Expected one frozen full pilot per method on donor 12.")
    for row in full.itertuples():
        params = json.loads(row.parameters)
        if params != SETTINGS[row.method][row.setting]:
            raise ValueError(f"The grid no longer matches the frozen {row.method} settings.")
        yield "full", row.method, row.donor, row.setting, params
    # These reduced retries are diagnostics only. Never include them in select_settings.
    for donor in (1, 12):
        yield "overlap", "PASTE2", donor, 0, {"s": "estimated"}
    yield "glmpca", "PASTE2", 1, 1, {"s": 0.25, "cost": "glmpca"}
    yield "training", "RAFT-UP", 1, 2, {"n_epoch": 3500, "stopthr": 1e-6}


def _check_workstation(cpu):
    import torch

    os.environ["NUMBA_CACHE_DIR"] = str(LOCAL / "numba")
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for method in ("moscot", "STalign", "RAFT-UP"):
        _add_packages(method)
    from moscot.problems.space import AlignmentProblem
    from paste2 import PASTE2, model_selection
    from STalign import STalign
    from raftup import _gene_cost_somde, _fsgw_utils_test_sparse, _recoverfull_new_new_knn

    if not cpu:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Check the NVIDIA driver and PyTorch installation.")
        x = torch.ones((8, 8), device="cuda")
        (x @ x).sum().item()
        print("CUDA check passed:", torch.cuda.get_device_name())
    for donor in tuning.TUNING_CROPS:
        a, b = tuning.tuning_pair(donor)
        if a.shape != (1000, 299) or b.shape != (1000, 299):
            raise ValueError(f"Unexpected tuning inputs for donor {donor}")
    if tuning.crop_sizes(12, full=True) != dict(n_source=9979, n_target=8257, matches=4559):
        raise ValueError("The full pilot does not match the original tuning pair.")
    print("All five methods and three tuning crops are available.")


def donor11_masks():
    """Supplementary size mismatch check, outside both tuning and the 26 pairs."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from .synthesize import embed_pair, load_counts, log_normalize

    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.3))
    colors = ["#cdd4dc", "#d87b16", "#8050aa", "#05766e"]
    for ax, (source, target) in zip(axes, ((0, 1), (2, 1), (0, 2))):
        a, b = (load_counts(f"adata24wk_donor_id_11_slice_{i}") for i in (source, target))
        for section in (a, b):
            section.X = log_normalize(section.X)
        embed_pair(a, b)
        targets = []
        # POT's balanced alpha is a convex weight. 0.5 keeps equal feature
        # and structure coefficients, like a linear multiplier of 1 in FUGW.
        for balanced, alpha in ((False, 1.0), (True, 0.5)):
            row = dict(source=source, target=target, n_source=a.n_obs, n_target=b.n_obs,
                       balanced=balanced, alpha_cluster=alpha)
            with warnings.catch_warnings(record=True) as caught:
                try:
                    masks = hierarchical_pairwise_align(
                        a, b, use_gpu=False, balanced=balanced, alpha_cluster=alpha,
                        refine_footprint=True, footprint_only=True)
                    row.update(status="empty" if masks["empty"] else "ok",
                               pose_refined=masks["pose_refined"], anchors=masks["anchors"],
                               inlier_fraction=masks["inlier_fraction"],
                               source_fraction=masks["source"].mean(), target_fraction=masks["target"].mean())
                    if not masks["empty"]:
                        targets.append(masks["target"])
                except Exception as exc:
                    row.update(status="error", error=str(exc))
                row["warnings"] = sorted({str(w.message) for w in caught})
            rows.append(row)
            print(source, target, balanced, row["status"], row.get("source_fraction"),
                  row.get("target_fraction"), flush=True)
        ax.set_axis_off()
        ax.set_aspect("equal")
        title = f"Slice {source} → {target}"
        if len(targets) == 2:
            u, v = targets
            iou = (u & v).sum() / (u | v).sum()
            for row in rows[-2:]:
                row["target_mask_iou_between_solvers"] = iou
            ax.scatter(*b.obsm["spatial"].T, c=np.take(colors, u + 2 * v), s=2, linewidths=0)
            title += f"   ·   IoU {iou:.2f}"
        ax.set_title(title, fontsize=11)
    labels = ["Neither", "Unbalanced only", "Balanced only", "Both"]
    handles = [Line2D([], [], marker="o", linestyle="", color=c, label=l) for c, l in zip(colors, labels)]
    fig.suptitle("Donor 11    /    Target cells selected before refinement", fontweight="bold")
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 0.98))
    fig.savefig(RESULTS.with_name("donor11_footprints.png"), dpi=180)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(RESULTS.with_name("donor11_footprints.csv"), index=False, lineterminator="\n")


def _simulation_pairs(*, focused=None):
    """Validate the full design before splitting off the nine seed-0 standard pairs."""
    table = pd.read_csv(synthesize.SIMULATION_PAIRS)
    conditions = [(s, "standard") for s in (0.25, 0.50, 0.75)]
    conditions += [(0.50, "strong_warp"), (0.50, "class_imbalance")]
    expected = {(d, seed, s, c) for d in (8, 10, 2) for seed in range(3) for s, c in conditions}
    observed = set(zip(table.donor_id, table.seed, table.nominal_overlap, table.condition))
    if (len(table) != len(expected) or not table.pair_id.is_unique or observed != expected
            or not table.focused.equals(table.seed.eq(0) & table.condition.eq("standard"))):
        raise ValueError("Check the simulation design in simulation_pairs.csv.")
    pairs = table if focused is None else table[table.focused == focused]
    sections = pd.read_csv(synthesize.SECTION_INVENTORY, index_col="section").loc[pairs.section]
    if not sections.split.eq("test").all() or sections.donor_id.tolist() != pairs.donor_id.tolist():
        raise ValueError("Simulation pairs must use the listed test donors.")
    for path in [synthesize.SIMULATION_DATA, *(ROOT / f for f in sections.source_file.unique())]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Extract phase5-inputs.zip from the repository root.")
    return {(r.donor_id, r.pair_id): dict(n_source=r.n_source, n_target=r.n_target, matches=r.n_shared)
            for r in pairs.itertuples()}


def baseline_simulations(method):
    """Run a frozen CPU baseline on the same simulation pairs as INCENT."""
    parser = argparse.ArgumentParser(prog=f"python -m src.pilot {method.lower()}")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--focused", action="store_true", help="Run the nine seed-0 standard pairs.")
    mode.add_argument("--remaining", action="store_true", help="Run the other 36 pairs.")
    parser.add_argument("--retry-workers", action="store_true",
                        help="Retry only worker_error rows and save a separate report.")
    args = parser.parse_args(sys.argv[2:])
    _, _, _, index, params = next(job for job in _workstation_jobs()
                                  if job[:2] == ("full", method))
    os.environ["NUMBA_CACHE_DIR"] = str(LOCAL / "numba")
    os.environ["JAX_PLATFORMS"] = "cpu"
    _add_packages(method)
    # Check the selected installation before launching any workers.
    if method == "moscot":
        from moscot.problems.space import AlignmentProblem
    else:
        from paste2 import PASTE2, model_selection

    pairs = _simulation_pairs(focused=args.focused)
    stage = "focused" if args.focused else "remaining"
    path = RESULTS.with_name(f"{method.lower()}_{stage}_cpu.csv")
    if args.retry_workers:
        if not path.is_file():
            parser.error(f"Missing original report: {path}")
        previous = pd.read_csv(path)
        failed = previous[previous.status == "worker_error"]
        if failed.empty:
            print("No worker errors to retry.")
            return
        keys = set(zip(failed.donor, failed.pair_id))
        if (not keys.issubset(pairs) or previous.pair_id.duplicated().any()
                or any(r.method != method or r.case != "frozen" or r.setting != index
                       or json.loads(r.parameters) != params for r in failed.itertuples())):
            parser.error(f"Unexpected or duplicate worker records in {path}.")
        pairs = {k: v for k, v in pairs.items() if k in keys}
        path = path.with_name(f"{path.stem}_retries.csv")
    _run_comparisons(method, index, {"frozen": params}, pairs, path, "cpu", full=True, resume=True)


def registration():
    """Paired INCENT diagnostics. Never enter the frozen grid or workstation table."""
    import torch

    parser = argparse.ArgumentParser(prog="python -m src.pilot registration")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reduced", action="store_true", help="Run both versions on 1,000 cells per side on CPU.")
    mode.add_argument("--masks", action="store_true", help="Check full CPU footprints without fine alignment.")
    mode.add_argument("--cpu", action="store_true", help="Use CPU for full end-to-end comparisons.")
    mode.add_argument("--focused", action="store_true", help="Compare both versions on nine full test pairs on CUDA.")
    mode.add_argument("--remaining", action="store_true", help="Compare both versions on the other 36 pairs on CUDA.")
    args = parser.parse_args(sys.argv[2:])
    device = "cpu" if args.reduced or args.masks or args.cpu else "cuda"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("Full validation requires CUDA. Use --reduced or --masks for local checks.")
    stage = "reduced" if args.reduced else "masks" if args.masks else device
    simulation = args.focused or args.remaining
    if simulation:
        stage = "focused_cuda" if args.focused else "remaining_cuda"
        pairs = _simulation_pairs(focused=args.focused)
    else:
        pairs = {(d, None): tuning.crop_sizes(d, full=not args.reduced) for d in tuning.TUNING_CROPS}
    path = RESULTS.with_name(f"registration_{stage}.csv")
    variants = {case: dict(gamma=0.25, numItermaxEmd=1_000_000,
                           refine_footprint=case == "corrected", footprint_only=args.masks)
                for case in ("original", "corrected")}
    rows = _run_comparisons("INCENT", 3, variants, pairs, path, device, full=not args.reduced,
                            resume=simulation)
    if simulation:
        scores = pd.DataFrame(rows).pivot(index="pair_id", columns="case", values="top1")
        print("Top-1 change in percentage points")
        print((100 * (scores.corrected - scores.original)).round(2).to_string())
    elif not args.masks:
        _registration_checks(rows)


def _run_comparisons(method, index, variants, pairs, path, device, *, full, resume):
    """Checkpoint each attempt separately from the tuning and workstation tables."""
    import torch

    rows = []
    if resume and path.exists():
        rows = pd.read_csv(path, float_precision="round_trip").to_dict("records")
    completed = {(r["pair_id"], r["case"]): r for r in rows}
    if len(completed) != len(rows) or any((r["donor"], r["pair_id"]) not in pairs
                                         or r["case"] not in variants for r in rows):
        raise ValueError("Unexpected or duplicate simulation trials.")
    for (donor, pair_id), sizes in pairs.items():
        for case, params in variants.items():
            prior = completed.get((pair_id, case))
            if prior is not None:
                if (json.loads(prior["parameters"]) != params or prior["device"] != device
                        or prior["method"] != method or prior["setting"] != index or prior["full"] != full
                        or (prior["status"] == "ok" and any(prior[k] != v for k, v in sizes.items()))):
                    raise ValueError(f"Stale simulation record for {pair_id} {case}.")
                print("Already recorded", pair_id, case, prior["status"])
                continue
            print("Running", method, pair_id or donor, case, flush=True)
            row, = run(method, donor, [index], full=full, case=case, device=device,
                       params=params, pair_id=pair_id)
            if row["status"] == "ok" and any(row[k] != v for k, v in sizes.items()):
                raise ValueError("Unexpected crop sizes.")
            row.update(parameters=json.dumps(params, sort_keys=True), torch_version=str(torch.__version__),
                       hardware=torch.cuda.get_device_name() if device == "cuda" else platform.processor())
            rows.append(row)
            tmp = path.with_suffix(".tmp")
            pd.DataFrame(rows).to_csv(tmp, index=False, lineterminator="\n")
            tmp.replace(path)
            metric = "retention" if method == "INCENT" else "mass"
            print(row["status"], metric, row.get(metric), "top-1", row.get("top1"),
                  row.get("error", ""), flush=True)
    print("Report:", path)
    if any(row["status"] != "ok" for row in rows):
        raise SystemExit("Some trials failed or hit an iteration limit. Inspect the report before comparing.")
    return rows


def _registration_checks(rows):
    """Apply the decision rule only to tuning runs."""
    checks = []
    for old, new in zip(rows[::2], rows[1::2]):
        improved = (new["top1"] > old["top1"] and new["foscttm"] <= old["foscttm"]
                    and new["retention"] >= old["retention"]
                    and all(new[k] >= old[k] for k in ("source_overlap_iou", "target_overlap_iou")))
        checks.append(improved)
        print(f"Donor {old['donor']} top-1 change {100 * (new['top1'] - old['top1']):+.2f} pp",
              "passed" if improved else "review")
    if all(checks):
        print("All three tuning comparisons passed. Keep the corrected variant separate for testing.")
    else:
        print("Mixed tuning results. Keep the original method and review the affected pairs.")


def workstation():
    """Repeat the five full pilots and optional diagnostics without rewriting CPU results."""
    import torch

    parser = argparse.ArgumentParser(prog="python -m src.pilot workstation")
    parser.add_argument("stage", choices=["check", "full", "diagnostics", "verify"])
    parser.add_argument("--cpu", action="store_true", help="Use CPU for every method.")
    parser.add_argument("--retry-failed", action="store_true", help="Keep previous attempts and retry failures.")
    args = parser.parse_args(sys.argv[2:])
    jobs = list(_workstation_jobs())
    if args.stage == "check":
        _check_workstation(args.cpu)
        return

    rows = []
    if WORKSTATION_RESULTS.exists():
        rows = pd.read_csv(WORKSTATION_RESULTS, keep_default_na=False).to_dict("records")
    if args.stage != "verify":
        _check_workstation(args.cpu)
    for case, method, donor, index, params in jobs:
        if args.stage != "verify" and (case == "full") != (args.stage == "full"):
            continue
        prior = [r for r in rows if (r["case"], r["method"], r["donor"]) == (case, method, donor)]
        if prior:
            row = prior[-1]
            row = dict(row, status=_solver_status(row))
            if json.loads(row["parameters"]) != params or row["setting"] != index:
                raise ValueError(f"Stale workstation record for {case} {method} {donor}.")
        if args.stage == "verify":
            if not prior:
                raise ValueError(f"Missing {case} {method} donor {donor}.")
            if row["status"] == "ok" and case != "glmpca":
                if not all(0 <= float(row[k]) <= 1 for k in ("top1", "foscttm")):
                    raise ValueError(f"Invalid scores for {method}.")
            score = row.get("top1", "") if row["status"] == "ok" else ""
            print(case, method, donor, row["device"], row["status"], score)
            continue
        if prior and (not args.retry_failed or row["status"] == "ok"):
            print("Already recorded:", case, method, donor, row["status"])
            continue
        device = "cuda" if not args.cpu and method in CUDA_METHODS else "cpu"
        print("Running", case, method, "donor", donor, "on", device, flush=True)
        row, = run(method, donor, [index], full=case == "full", case=case, device=device, params=params)
        row["status"] = _solver_status(row)
        row.update(tuning.crop_sizes(donor, full=case == "full"))
        row.update(attempt=len(prior) + 1, parameters=json.dumps(params, sort_keys=True),
                   torch_version=str(torch.__version__), python=platform.python_version(),
                   system=platform.system(), cpu=platform.processor(),
                   ram_gib=round(psutil.virtual_memory().total / 2**30, 1))
        if device == "cuda":
            gpu = torch.cuda.get_device_properties(0)
            row.update(gpu=gpu.name, vram_gib=round(gpu.total_memory / 2**30, 1),
                       cuda_version=torch.version.cuda)
        rows.append(row)
        tmp = WORKSTATION_RESULTS.with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(tmp, index=False, lineterminator="\n")
        tmp.replace(WORKSTATION_RESULTS)
        print(row["status"], row.get("error", ""), flush=True)
    print("Workstation report:", WORKSTATION_RESULTS)


if __name__ == "__main__":
    if sys.argv[1:2] in (["paste2"], ["moscot"]):
        baseline_simulations("PASTE2" if sys.argv[1] == "paste2" else "moscot")
        raise SystemExit(0)
    if sys.argv[1:] == ["donor11"]:
        donor11_masks()
        raise SystemExit(0)
    if sys.argv[1:2] == ["registration"]:
        registration()
        raise SystemExit(0)
    if sys.argv[1:2] == ["workstation"]:
        workstation()
        raise SystemExit(0)
    if sys.argv[1:2] != ["_worker"]:
        raise SystemExit("Expected a public pilot subcommand or _worker.")
    method, donor, size, *indices = sys.argv[2:]
    _add_packages(method)
    cache = {}
    for index in indices:
        print(f"Starting {method} {donor} {size} {index}", file=sys.stderr, flush=True)
        with contextlib.redirect_stdout(sys.stderr):
            result = trial(method, int(donor), int(index), size == "full", cache=cache,
                           device=os.environ.get("INCENT_DEVICE", "cpu"),
                           pair_id=os.environ.get("INCENT_PAIR_ID") or None,
                           params=json.loads(os.environ.get("INCENT_PARAMS", "null")))
        mem = psutil.Process().memory_info()
        result["peak_mib"] = round(getattr(mem, "peak_wset", mem.rss) / 2**20, 1)
        print("RESULT " + json.dumps(result, allow_nan=False), flush=True)
