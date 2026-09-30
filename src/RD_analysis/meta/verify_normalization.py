#!/usr/bin/env python3
import os
import sys
import pickle
import numpy as np
import h5py
import matplotlib.pyplot as plt

# Bootstrap: this file lives 1 level under RD_analysis/ (meta/), so add
# RD_analysis/ to sys.path to import the plain, top-level path_config.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import path_config

def main():
    monkey_ID = "N"
    mat_path = f"{path_config.TVSD_ROOT}/monkey{monkey_ID}/THINGS_normMUA_{monkey_ID}.mat"
    pkl_path = f"{path_config.TEST_DATA_ROOT}/monkey_{monkey_ID}/inspect_data/monkey_{monkey_ID}_zscore_exact_article.pkl"

    # =========================================================================
    # 1. LOAD THE AUTHORS' MAT FILE
    # =========================================================================
    print("[1] Loading MAT file with h5py...")
    with h5py.File(mat_path, 'r') as mat_data:
        # Read the dataset into a numpy array
        mat_reps = mat_data['test_MUA_reps'][:]
        
    print(f" -> Raw h5py MAT shape: {mat_reps.shape}")
    
    # h5py loads MATLAB matrices backwards. 
    # If it loaded as (1024, 100, 30), we transpose it to (30, 100, 1024)
    if mat_reps.shape[-1] == 30: 
        mat_reps = np.transpose(mat_reps, (2, 1, 0))
    # If it loaded as (30, 100, 1024) directly, we leave it alone
    elif mat_reps.shape[0] == 1024 or mat_reps.shape[0] == 960:
        mat_reps = np.transpose(mat_reps, (2, 1, 0))
        
    print(f" -> MAT shape aligned to: {mat_reps.shape}")

    # =========================================================================
    # 2. LOAD YOUR REPLICATED PKL FILE
    # =========================================================================
    print("[2] Loading PKL file...")
    with open(pkl_path, 'rb') as f:
        pkl_data = pickle.load(f)

    # Your data_loader_from_raw.py now saves a list with a dict containing the matrix
    pkl_reps = pkl_data[0]['test_MUA_reps']
        
    print(f" -> PKL shape extracted: {pkl_reps.shape}")

    # =========================================================================
    # 3. STATISTICAL COMPARISON
    # =========================================================================
    print("\n[3] Comparing Data...")
    
    # Filter out NaNs (dead channels or missing data)
    valid_mask = np.isfinite(mat_reps) & np.isfinite(pkl_reps)
    
    mat_flat = mat_reps[valid_mask]
    pkl_flat = pkl_reps[valid_mask]
    
    if len(mat_flat) == 0:
        print("❌ ERROR: No overlapping valid data points found. Check your shapes and indices.")
        return

    # Calculate metrics
    correlation = np.corrcoef(mat_flat, pkl_flat)[0, 1]
    mae = np.mean(np.abs(mat_flat - pkl_flat))
    
    print("-" * 40)
    print(f"Pearson Correlation:  {correlation:.6f}")
    print(f"Mean Absolute Error:  {mae:.6f}")
    print("-" * 40)
    
    if correlation > 0.99 and mae < 0.01:
        print("✅ PERFECT MATCH: Your pipeline exactly replicates the TVSD article!")
    else:
        print("⚠️ MISMATCH: There is a discrepancy between the datasets.")

    # =========================================================================
    # 4. VISUALIZATION
    # =========================================================================
    # Plot a random sample of 10,000 points to prevent plotting overload
    sample_size = min(10000, len(mat_flat))
    idx = np.random.choice(len(mat_flat), sample_size, replace=False)
    
    plt.figure(figsize=(6, 6))
    plt.scatter(mat_flat[idx], pkl_flat[idx], alpha=0.3, color='blue', s=2)
    plt.plot([-3, 3], [-3, 3], color='red', linestyle='--') # Identity line
    plt.xlabel("Authors' Normalized MUA (MAT)")
    plt.ylabel('Manually Normalized MUA (PKL)')
    plt.title(f'Normalization Verification\nr={correlation:.4f}')
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()