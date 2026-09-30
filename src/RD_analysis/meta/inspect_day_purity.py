import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.patches as mpatches
from collections import defaultdict
import os
import sys

# Bootstrap: this file lives 1 level under RD_analysis/ (meta/), so add
# RD_analysis/ to sys.path to import the plain, top-level path_config.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import path_config

def check_pure_repetitions(monkey):
    raw_path = f"{path_config.TEST_DATA_ROOT}/monkey_{monkey}/test_trials_full_data_monkey_{monkey}.pkl"
    
    print(f"Loading data from {raw_path}...\n")
    with open(raw_path, 'rb') as f:
        raw_data = pickle.load(f)
        
    # Dictionary to hold the count of day_ids for each repetition
    rep_counts = defaultdict(lambda: defaultdict(int))
    
    # Grid for visualization: 30 repetitions x 100 images
    grid = np.full((30, 100), np.nan)
    
    for tr in raw_data:
        rep_idx = int(tr['allmat_row'][3]) - 1 
        img_idx = int(tr['stimulus_id']) - 1  # 1-100 -> 0-99
        day_id = int(tr['day_id'])
        
        rep_counts[rep_idx][day_id] += 1
        grid[rep_idx, img_idx] = day_id
        
    # --- 1. CLI Output ---
    print(f"Monkey {monkey} - Image Day-Distribution per Repetition")
    print(f"{'Repetition':<12} | {'Day 1':<6} | {'Day 2':<6} | {'Day 3':<6} | {'Day 4':<6} | Status")
    print("-" * 65)
    
    pure_reps_per_day = {1: 0, 2: 0, 3: 0, 4: 0}
    
    for rep_idx in range(30):
        counts = rep_counts[rep_idx]
        d1 = counts.get(1, 0)
        d2 = counts.get(2, 0)
        d3 = counts.get(3, 0)
        d4 = counts.get(4, 0)
        
        status = "Mixed"
        for day, count in counts.items():
            if count == 100:
                status = f"Pure Day {day}"
                pure_reps_per_day[day] += 1
                break
                
        print(f"Rep {rep_idx:>2}       | {d1:<6} | {d2:<6} | {d3:<6} | {d4:<6} | {status}")
        
    print("\n--- Summary of STRICTLY PURE Repetitions ---")
    for day, count in pure_reps_per_day.items():
        print(f"Day {day}: {count} pure repetitions")
    print("=" * 65)
    
    # --- 2. Visualization ---
    # Made figure slightly wider to comfortably fit the legend
    fig, ax = plt.subplots(figsize=(16, 6)) 
    
    # 4 distinct colors for Day 1, 2, 3, 4
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    cmap = ListedColormap(colors)
    bounds = [0.5, 1.5, 2.5, 3.5, 4.5]
    norm = BoundaryNorm(bounds, cmap.N)
    
    # Plot the grid (Y=Repetitions, X=Images)
    cax = ax.imshow(grid, aspect='auto', cmap=cmap, norm=norm, origin='upper', interpolation='none')
    
    # Formatting
    ax.set_title(f"Monkey {monkey}: Recording Day per Image & Repetition", fontsize=16, fontweight='bold', pad=15)
    ax.set_xlabel("Image ID (1 - 100)", fontsize=12)
    ax.set_ylabel("Repetition ID (0 - 29)", fontsize=12)
    
    # Setup major ticks for numbers
    ax.set_xticks(np.arange(0, 100, 5))
    ax.set_xticklabels(np.arange(1, 101, 5))
    ax.set_yticks(np.arange(0, 30, 2))
    ax.set_yticklabels(np.arange(0, 30, 2))
    
    # Setup minor ticks exactly between the pixels to draw the cell boundaries
    ax.set_xticks(np.arange(-0.5, 100, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 30, 1), minor=True)
    
    # Draw a clean grid exactly on the minor ticks
    ax.grid(which='minor', color='black', linestyle='-', linewidth=0.5, alpha=0.3)
    ax.grid(which='major', visible=False) # Hide the default major grid
    
    # Hide the little tick marks for the minor grid so it just looks like cell walls
    ax.tick_params(which='minor', bottom=False, left=False)
    
    # Custom Legend using square patches
    legend_patches = [mpatches.Patch(color=colors[i], label=f'Day {i+1}') for i in range(4)]
    ax.legend(handles=legend_patches, bbox_to_anchor=(1.02, 1), loc='upper left', 
              title="Recording Day", title_fontsize=13, fontsize=12, frameon=True, edgecolor='black')
    
    plt.tight_layout()
    
    # Save image to the same directory as the raw data
    save_dir = f"{path_config.TEST_DATA_ROOT}/monkey_{monkey}"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"recording_day_grid_monkey_{monkey}.png")
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved visualization grid to: {save_path}\n")

if __name__ == "__main__":
    check_pure_repetitions("F")
    check_pure_repetitions("N")