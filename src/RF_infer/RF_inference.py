import argparse
import sys
from typing import List

from . import npc

import numpy as np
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
        "--monkey_ID",
        type=str,
        nargs="+",
        required=True,
        help="Monkey names list. Must align with --roi_names length.",
    )
    args.add_argument(
        "--ROI",
        type=str,
        nargs="+",
        required=True,
        help="ROI names list. Must align with --monkey_ID length.",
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


import matplotlib.pyplot as plt

def plot_corr_and_reliability(corrs, mean_reliab, title="corr & reliability", reliab_thr=0.3):
    corrs = np.asarray(corrs)
    mean_reliab = np.asarray(mean_reliab)
    x = np.arange(len(corrs))

    bad = mean_reliab < reliab_thr
    colors = np.where(bad, "red", "C0")  # red if unreliable, else default

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(12, 5))

    ax1.bar(x, corrs, color=colors)
    ax1.set_ylabel("corr")
    ax1.set_title(title)

    ax2.bar(x, mean_reliab, color=colors)
    ax2.axhline(reliab_thr, linestyle="--", linewidth=1)
    ax2.set_ylabel("reliability")
    ax2.set_xlabel("electrode ID")

    plt.tight_layout()
    plt.show()
    
def main() -> int:
    args = parse_args()

    # -------------------------
    # Inference loop start
    # -------------------------
    
    print("======================")
    print(f"Processing: {args.monkey_ID[0]}, {args.ROI[0]}")

    # 1. Pick best layer from correlations across layers
    layers = None
    corr, best_layer = npc.plot_layer_corrs(args.parameter_path, args.monkey_ID, layers, args.ROI[0], single=True) # In this implementation, only one score using certain layer is given, so this is not neccesary
    print("Best layer:", corr, best_layer) #extract all tested parameters for the best layer, and name of the best layer

    # 2. Load trained model for that layer
    monkey_model, n_neurons = npc.load_trained_model(args.train_score_path, args.model_path, args.monkey_ID, args.ROI[0], best_layer)
    
    # 3. Compute validation correlations based on validation data, comparing the model's output and GT of MUA
    threshold = 0.3
    corrs, reliab_corrs, mean_reliab, channel_mask = npc.compute_val_corrs(args.data_path, args.monkey_ID, monkey_model, args.ROI[0], device=args.device, threshold = threshold)
    print(f"all corrs: {np.array(corrs).shape}, only reliable corrs: {np.array(reliab_corrs).shape}, mean_reliab: {mean_reliab.shape}, the number of good neurons: {np.sum(channel_mask)}")
    #all corrs: (512,), only reliable corrs: (332,), mean_reliab: (512,), the number of good neurons: 332
    
    # 4. compare corrs and mean_reliab in the same plot
    plot_corr_and_reliability(corrs, mean_reliab, title="V1 validation")
    exit()

    # 5. Select good neurons which the trained model could infer its MUA properly from image latents, extracted from the best layer
    goods, bads, all_good_rfs, all_neurons = npc.good_neurons(monkey_model, n_neurons, corrs, make_plots=False, mode="ALL")
    print(f"{goods.shape[0]} neurons out of {n_neurons} neurons are used to infer the RF")

    # 6. fit Gaussian to estimate RF centers
    # used_neurons=goods #default
    used_neurons=all_neurons

    _ = npc.gaussian_RFs(
        args.RF_save_path,
        all_good_rfs,
        used_neurons, #used_neurons
        all_neurons, #all_neurons
        corrs,
        args.pixperdeg,
        args.stim_size,
        args.mask_size,
        monkey_model,
        args.monkey_ID,
        args.ROI,
        args.shift_x,
        args.shift_y,
        ch_info=[reliab_corrs, mean_reliab, channel_mask, goods],
        #ch_info: corrs calculated on reliable neurons(strongest), all reliablity, index for reliable neurons, index for default good corrs neurons
    )

    # 7. Generate MEIs
    # npc.generate_MEIS(gen_path, monkey_model, monkey_name, goods, roi)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
