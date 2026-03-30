import os
import h5py
import pickle
import numpy as np

import torch
from torchvision import transforms
import toml
import random
import argparse

from load_mat import load_mat_file, retrieve_exp_imgs


def build_argparser():
    p = argparse.ArgumentParser(description="Extract TVSD MUA + corresponding THINGS images and save as pkl.")

    # Core experiment / ROI
    p.add_argument("--ROI", type=str, help="ROI key in config.toml map")
    p.add_argument("--monkey_ID", type=str, help="Monkey ID")

    # Paths
    p.add_argument("--toml_path", type=str, help="Path to config.toml (must include cfg['map'][ROI]).")
    p.add_argument("--norm_MUA_mat", type=str, help="Path to THINGS_normMUA.mat")
    p.add_argument("--things_imgs_mat", type=str, help="path to things_imgs.mat")
    p.add_argument("--THINGS_path", default=None, type=str, help="path to actual THINGS images directory")

    # Split params
    p.add_argument("--seed", default=42, type=int, help="Random seed for splitting.")

    # Output
    p.add_argument("--output_path", default=None, type=str, help="path of outputs pkl path")

    # Image preprocessing
    p.add_argument("--img_size", default=224, type=int, help="Resize images to this size (default 224).")


    
    return p


def main():
    args = build_argparser().parse_args()

    # --- load config ---
    cfg = toml.load(args.toml_path)

    # --- load all normalized data ---
    print("Loading normalized MUA data...: ", args.norm_MUA_mat)
    data = load_mat_file(args.norm_MUA_mat)
    print(data.keys())

    # --- extract ROI range ---
    index_start, index_end = cfg[f"map_{args.monkey_ID[0]}"][args.ROI]
    print(f"data of ROI:{args.ROI} are from {index_start} to {index_end}")

    # --- train / test MUA ---
    train_mua = data["train_MUA"][:, index_start - 1:index_end]
    test_mua = data["test_MUA"][:, index_start - 1:index_end]
    print(f"{args.ROI} train data shape: {train_mua.shape}")
    print(f"{args.ROI} test  data shape: {test_mua.shape}, data: {data["test_MUA"].shape}")

    train_image_ids = load_mat_file(
        args.things_imgs_mat,
        mode="hdf5storage",
        data_type="train_imgs",
        THINGS_PATH=args.THINGS_path
    )

    #for test images, both averaged test and test reps MUA
    test_image_ids = load_mat_file(
        args.things_imgs_mat,
        mode="hdf5storage",
        data_type="test_imgs",
        THINGS_PATH=args.THINGS_path
    )

    # --- pre-process for image dataset ---
    transform = transforms.Compose([
        transforms.Resize(args.img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # --- retrieve image tensors actually shown in the experiment ---
    import time
    start = time.time()

    # ---- normal mode (existing behavior) ----
    train_img, train_labels = retrieve_exp_imgs(exp_img_dict=train_image_ids, imgs_path=args.THINGS_path, transform=transform)
    test_img, test_labels = retrieve_exp_imgs(exp_img_dict=test_image_ids, imgs_path=args.THINGS_path, transform=transform)
    print("image retrieval time: ", time.time() - start)

    output = {
        "train_img": train_img,
        "test_img": test_img,
        "train_mua": train_mua,
        "test_mua": test_mua,
        "train_labels": train_labels,
        "test_labels": test_labels,
        "train_img_paths": [train_image_ids[i] for i in range(len(train_image_ids))],
        "test_img_paths": [test_image_ids[i] for i in range(len(test_image_ids))],
    }

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with open(args.output_path, "wb") as f:
        pickle.dump(output, f, protocol=4)

    print(f"Saved: {args.output_path}")


if __name__ == "__main__":
    main()
