import argparse
import sys
from typing import List

from . import npc


def parse_args() -> argparse.Namespace:

    args = argparse.ArgumentParser(description="NPC monkey inference-only script (from NPC_monkey.ipynb).")

    # --- Data / identifiers ---
    args.add_argument(
        "--RF_save_path",
        type=str,
        required=True,
        help="Base path to the experiment folder (same as notebook gen_path).",
    )
    args.add_argument(
        "--monkey_names",
        type=str,
        nargs="+",
        required=True,
        help="Monkey names list. Must align with --roi_names length.",
    )
    args.add_argument(
        "--roi_names",
        type=str,
        nargs="+",
        required=True,
        help="ROI names list. Must align with --monkey_names length.",
    )

    # --- Layers ---
    # args.add_argument(
    #     "--layers",
    #     type=str,
    #     nargs="+",
    #     required=True,
    #     help=(
    #         "Layer list used to pick the best layer. "
    #         "This script follows notebook behavior: uses layers[1:] for plot_layer_corrs."
    #     ),
    # )

    # --- MEI / stimulus constants ---
    args.add_argument("--seed", type=int, default=0, help="Random seed for MEI generation.")
    args.add_argument("--pixperdeg", type=float, default=25.92, help="Pixels per degree.")
    args.add_argument("--stim_size", type=int, default=500, help="Stimulus size (pixels).")
    args.add_argument("--mask_size", type=int, default=128, help="Mask size (pixels).")
    args.add_argument("--shift_x", type=int, default=100, help="Stimulus x-shift (pixels).")
    args.add_argument("--shift_y", type=int, default=100, help="Stimulus y-shift (pixels).")
    args.add_argument("--data_path", type=str, help="preprocessed data including MUA and images")
    args.add_argument("--parameter_path", type=str, help="results from GridSearch")
    args.add_argument("--train_score_path", type=str, help="score saved in the model training")
    args.add_argument("--model_path", type=str, help="trained models")
    args.add_argument("--device", type=str, help="device to run")
    args.add_argument("--reliab", type=float, default=None, help="use reliable neurons")

    return args.parse_args()


def main() -> int:
    args = parse_args()

    # -------------------------
    # Input validation
    # -------------------------
    # Process:
    # - ensure we can zip monkey_names and roi_names safely
    if len(args.monkey_names) != len(args.roi_names):
        print(
            f"ERROR: --monkey_names (n={len(args.monkey_names)}) and --roi_names (n={len(args.roi_names)}) "
            "must have the same length.",
            file=sys.stderr,
        )
        return 2

    RF_save_path: str = args.RF_save_path
    monkey_names: List[str] = args.monkey_names
    roi_names: List[str] = args.roi_names
    # layers: List[str] = args.layers

    seed = args.seed
    pixperdeg = args.pixperdeg
    stim_size = args.stim_size
    mask_size = args.mask_size
    shift_x = args.shift_x
    shift_y = args.shift_y

    # -------------------------
    # Inference loop start
    # -------------------------
    
    print("======================")
    print(f"Processing: {args.monkey_names}, {args.roi_names}")

    # 0. set variables
    # data_filename = '/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/processed_data/data_F_v1.pkl'
    # parameter_path = '/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/training/grid_results/params_F_v1.pkl'
    # train_score_path = '/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/training/score/score_F_v1.pkl'
    # model_path = '/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/training/model_outputs/F_v1_mixed3b.pt'
    # device = 'mps'

    # 1. Pick best layer from correlations across layers
    layers = None
    corr, best_layer = npc.plot_layer_corrs(args.parameter_path, args.monkey_names, layers, args.roi_names, single=True) # In this implementation, only one score using certain layer is given, so this is not neccesary
    print("Best layer:", corr, best_layer) #extract all tested parameters for the best layer, and name of the best layer

    # 2. Load trained model for that layer
    monkey_model, n_neurons = npc.load_trained_model(args.train_score_path, args.model_path, args.monkey_names, args.roi_names, best_layer)
    
    # 3. Compute validation correlations based on validation data, comparing the model's output and GT of MUA
    corrs = npc.compute_val_corrs(args.data_path, args.monkey_names, monkey_model, args.roi_names, device=args.device)

    # 4. Select good neurons which the trained model could infer its MUA properly from image latents, extracted from the best layer
    goods, all_good_rfs = npc.good_neurons(monkey_model, n_neurons, corrs, make_plots=False)

    print(f"{goods.shape[0]} neurons out of {n_neurons} neurons are used to infer the RF")

    _ = npc.gaussian_RFs(
        RF_save_path,
        all_good_rfs,
        goods,
        corrs,
        # all_corrs,
        # seed,
        pixperdeg,
        stim_size,
        mask_size,
        monkey_model,
        args.monkey_names,
        args.roi_names,
        shift_x,
        shift_y,
    )

    # Generate MEIs
    # npc.generate_MEIS(gen_path, monkey_model, monkey_name, goods, roi)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
