"""
Build Optuna SQLite history from existing PKL search results.

Run from MUA_analysis root:
python -m src.train.dataset.pkl_to_optuna_db \
  --pkl_dir /Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/Mar_28th_2347/training/grid_results \
  --db_path /Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/Mar_28th_2347/training/optuna/optuna_history.db
"""

import argparse
import glob
import os
import pickle
from pathlib import Path

import numpy as np
import optuna
from optuna.distributions import CategoricalDistribution, FloatDistribution
from optuna.trial import TrialState


def parse_args():
    p = argparse.ArgumentParser(description="Import PKL HPO results into Optuna SQLite DB.")
    p.add_argument("--pkl_dir", type=str, required=True, help="Directory containing result PKLs.")
    p.add_argument("--db_path", type=str, required=True, help="Output sqlite file path for Optuna history.")
    p.add_argument(
        "--study_mode",
        type=str,
        default="per_file",
        choices=["per_file", "single"],
        help="per_file: one study per pkl file, single: one shared study",
    )
    p.add_argument(
        "--single_study_name",
        type=str,
        default="restored_hpo",
        help="Study name when --study_mode single",
    )
    p.add_argument("--direction", type=str, default="maximize", choices=["maximize", "minimize"])
    return p.parse_args()


def sanitize_study_name(name: str) -> str:
    # Optuna allows broad chars, but keep robust names.
    out = []
    for ch in name:
        if ch.isalnum() or ch in ("_", "-", "."):
            out.append(ch)
        else:
            out.append("_")
    return "".join(out)


def infer_distributions(params_rows):
    lr_vals = [float(r[1]) for r in params_rows]
    sw_vals = [float(r[2]) for r in params_rows]
    sp_vals = [float(r[3]) for r in params_rows]
    wd_vals = [float(r[4]) for r in params_rows]
    layer_vals = [str(r[0]) for r in params_rows]

    dists = {
        "learning_rate": FloatDistribution(min(lr_vals), max(lr_vals), log=True),
        "smooth_weight": FloatDistribution(min(sw_vals), max(sw_vals), log=True),
        "weight_decay": FloatDistribution(min(wd_vals), max(wd_vals), log=True),
    }

    # sparse_weight: if constant, keep categorical with one value.
    sp_unique = sorted(set(sp_vals))
    dists["sparse_weight"] = CategoricalDistribution(sp_unique)

    # layer: if multiple, keep categorical; if one, still categorical with one item for consistency.
    layer_unique = sorted(set(layer_vals))
    dists["layer"] = CategoricalDistribution(layer_unique)
    return dists


def add_trials_from_pkl(study, pkl_path: str):
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    if "params" not in data or "val_corrs" not in data:
        raise ValueError(f"{pkl_path}: missing required keys 'params' or 'val_corrs'")

    params_rows = data["params"]
    scores = np.asarray(data["val_corrs"], dtype=float)

    if len(params_rows) != len(scores):
        raise ValueError(f"{pkl_path}: len(params)={len(params_rows)} != len(val_corrs)={len(scores)}")

    if len(params_rows) == 0:
        return 0, 0

    dists = infer_distributions(params_rows)
    imported = 0
    skipped = 0

    existing_sig = set()
    for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)):
        p = t.params
        sig = (
            p.get("layer"),
            p.get("learning_rate"),
            p.get("smooth_weight"),
            p.get("sparse_weight"),
            p.get("weight_decay"),
            t.value,
        )
        existing_sig.add(sig)

    for row, score in zip(params_rows, scores):
        if not np.isfinite(score):
            skipped += 1
            continue

        params = {
            "layer": str(row[0]),
            "learning_rate": float(row[1]),
            "smooth_weight": float(row[2]),
            "sparse_weight": float(row[3]),
            "weight_decay": float(row[4]),
        }

        sig = (
            params["layer"],
            params["learning_rate"],
            params["smooth_weight"],
            params["sparse_weight"],
            params["weight_decay"],
            float(score),
        )
        if sig in existing_sig:
            skipped += 1
            continue

        trial = optuna.create_trial(
            params=params,
            distributions=dists,
            value=float(score),
            state=TrialState.COMPLETE,
        )
        study.add_trial(trial)
        existing_sig.add(sig)
        imported += 1

    study.set_user_attr("source_last_pkl", str(pkl_path))
    study.set_user_attr("source_last_count", int(len(params_rows)))
    return imported, skipped


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.db_path), exist_ok=True)

    storage = f"sqlite:///{Path(args.db_path).resolve()}"
    pkl_files = sorted(glob.glob(os.path.join(args.pkl_dir, "*.pkl")))
    if not pkl_files:
        raise FileNotFoundError(f"No .pkl found under: {args.pkl_dir}")

    print(f"Found {len(pkl_files)} pkl files")
    print(f"Optuna DB: {storage}")

    total_imported = 0
    total_skipped = 0

    for pkl_path in pkl_files:
        if args.study_mode == "single":
            study_name = args.single_study_name
        else:
            study_name = sanitize_study_name(Path(pkl_path).stem)

        study = optuna.create_study(
            study_name=study_name,
            direction=args.direction,
            storage=storage,
            load_if_exists=True,
        )

        imported, skipped = add_trials_from_pkl(study, pkl_path)
        total_imported += imported
        total_skipped += skipped
        print(f"[{study_name}] imported={imported}, skipped={skipped}, total_trials={len(study.trials)}")

    print("Done.")
    print(f"Total imported: {total_imported}")
    print(f"Total skipped:  {total_skipped}")
    print(f"DB saved at:    {Path(args.db_path).resolve()}")


if __name__ == "__main__":
    main()

