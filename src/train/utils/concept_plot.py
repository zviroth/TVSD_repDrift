import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.lines import Line2D

# --- 1. Math Setup & Helper Functions ---
u1 = np.array([1, -1, 0]) / np.sqrt(2)
u2 = np.array([1, 1, -2]) / np.sqrt(6)
baseline_val = 12
baseline_vec = np.array([baseline_val, baseline_val, baseline_val])

def get_base_triangle(angle_offset=0, radius=6):
    """Generates the 3 Image coordinates in the zero-mean plane."""
    pts = []
    for a in [0, 120, 240]:
        rad = np.radians(a + angle_offset)
        pts.append(radius * (np.cos(rad) * u1 + np.sin(rad) * u2))
    return np.array(pts)

base_pts = get_base_triangle()

# --- 2. Define the 4 Scenarios ---

# Case 1: Pearson STABLE, Euclidean STABLE (Rigid Rotation)
coords_c1 = {}
for r in [1, 2, 3]:
    coords_c1[r] = get_base_triangle(angle_offset=(r-1)*45) + baseline_vec

# Case 2: Pearson STABLE, Euclidean UNSTABLE (Isotropic Scaling)
coords_c2 = {}
for r in [1, 2, 3]:
    scale = 1.0 + (r-1) * 0.5  # Scales: 1.0, 1.5, 2.0
    coords_c2[r] = base_pts * scale + baseline_vec

# Case 3: Pearson UNSTABLE, Euclidean STABLE (Translation/Shift)
coords_c3 = {}
for r in [1, 2, 3]:
    shift = (r-1) * np.array([2*r, -3, r-1])  # Slide linearly
    coords_c3[r] = base_pts + shift + baseline_vec

# Case 4: Pearson UNSTABLE, Euclidean UNSTABLE (Deformation/Warping)
coords_c4 = {}
for r in [1, 2, 3]:
    warp = np.array([
        [(r-1)*2, -(r-1)*1, -(r-1)*1],   # Image 1 moves one way
        [-(r-1)*3, (r-1)*4, -(r-1)*1],   # Image 2 moves another way
        [0, -(r-1)*3, (r-1)*3]           # Image 3 moves a third way
    ])
    coords_c4[r] = base_pts + warp + baseline_vec

# --- 3. Plotting ---
fig = plt.figure(figsize=(20, 16))
scenarios = [
    (coords_c1, "Case 1: Pearson STABLE, Euclidean STABLE\n(Rigid Rotation)"),
    (coords_c2, "Case 2: Pearson STABLE, Euclidean UNSTABLE\n(Isotropic Scaling)"),
    (coords_c3, "Case 3: Pearson UNSTABLE, Euclidean STABLE\n(Translation / Shift)"),
    (coords_c4, "Case 4: Pearson UNSTABLE, Euclidean UNSTABLE\n(Independent Warping)")
]

colors = {1: '#1f77b4', 2: '#ff7f0e', 3: '#2ca02c'}
markers = ['o', 's', '^']

for i, (coords, title) in enumerate(scenarios):
    ax = fig.add_subplot(2, 2, i+1, projection='3d')
    
    # Plot the mean baseline as a star
    ax.scatter(*baseline_vec, color='red', s=300, marker='*', edgecolor='black', zorder=10)
    
    for r in [1, 2, 3]:
        pts = coords[r]
        # Close the triangle for plotting lines
        triangle_pts = np.vstack((pts, pts[0]))
        
        # Plot the edges (RDM)
        ax.plot(triangle_pts[:, 0], triangle_pts[:, 1], triangle_pts[:, 2], 
                color=colors[r], alpha=0.6, linestyle='-', linewidth=2.5)
        
        # Plot the vertices (Images)
        for img_idx in range(3):
            ax.scatter(pts[img_idx, 0], pts[img_idx, 1], pts[img_idx, 2], 
                       color=colors[r], marker=markers[img_idx], s=120, edgecolor='black', zorder=5)

    # Formatting
    ax.set_title(title, fontsize=16, fontweight='bold', pad=15)
    ax.set_xlabel('Neuron 1', labelpad=10)
    ax.set_ylabel('Neuron 2', labelpad=10)
    ax.set_zlabel('Neuron 3', labelpad=10)
    
    ax.set_xlim(0, 25)
    ax.set_ylim(0, 25)
    ax.set_zlim(0, 25)
    ax.view_init(elev=20, azim=45)

# --- 4. Global Legend ---
legend_elements = [
    Line2D([0], [0], color=colors[1], lw=3, label='Repetition 1 (Blue)'),
    Line2D([0], [0], color=colors[2], lw=3, label='Repetition 2 (Orange)'),
    Line2D([0], [0], color=colors[3], lw=3, label='Repetition 3 (Green)'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=12, label='Image 1'),
    Line2D([0], [0], marker='s', color='w', markerfacecolor='gray', markersize=12, label='Image 2'),
    Line2D([0], [0], marker='^', color='w', markerfacecolor='gray', markersize=12, label='Image 3'),
    Line2D([0], [0], marker='*', color='w', markerfacecolor='red', markeredgecolor='black', markersize=18, label='Mean Baseline')
]
fig.legend(handles=legend_elements, loc='lower center', ncol=7, fontsize=14, frameon=True, bbox_to_anchor=(0.5, 0.02))

plt.subplots_adjust(bottom=0.1, hspace=0.2, wspace=0.1)
plt.savefig("concept_plot.png", dpi=300, bbox_inches="tight")