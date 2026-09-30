"""
Shared helper for drawing a compact significance summary panel underneath a
sliding-window stability plot.

Used by re-plot-vec.py (conditions = PV vs TV) and re-plot-rdm.py (conditions
= the 4 RDM build-metric / compare-mode combinations), so every combined
sliding-window figure gets one extra row of subplots (one per ROI) showing,
at a glance, which condition(s) were significant at which time window, for
each monkey.

Coloring scheme:
- Asterisks are colored by monkey (blue F / orange N), matching the main
  line-plot figures.
- Each condition gets two stacked rows (monkey F above monkey N), grouped by
  a light background band drawn in the condition's own color.

Layout:
- Below the stacked asterisk rows, a plain timeline marks the pre-stimulus
  period in grey, the post-onset period in blue, and the exact stimulus
  onset time with a red arrow.
- Row y-ticks are just "F"/"N", colored by monkey. The monkey -> color and
  condition -> color mappings are each meant to be shown once, in shared
  legends built via `monkey_legend_handles()` / `condition_patch_handles()`
  below, rather than repeated as inline text on every ROI panel (which
  overlaps the asterisks when labels are long).
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# Matches the COLORS dict used for monkey lines in re-plot-vec.py / re-plot-rdm.py.
DEFAULT_MONKEY_COLORS = {'F': '#1f77b4', 'N': '#ff7f0e'}  # Blue for F, Orange for N


def monkey_legend_handles(monkeys, monkey_colors=DEFAULT_MONKEY_COLORS):
    """Build (handles, labels) for a legend mapping monkey -> color."""
    handles = [
        Line2D([0], [0], marker='*', linestyle='None', markersize=14,
               color=monkey_colors[m], markerfacecolor=monkey_colors[m])
        for m in monkeys
    ]
    labels = [f'Monkey {m}' for m in monkeys]
    return handles, labels


def condition_patch_handles(conditions):
    """Build (handles, labels) for a legend mapping condition -> background color."""
    handles = [Patch(facecolor=cond['color'], edgecolor='none', alpha=0.25) for cond in conditions]
    labels = [cond['label'] for cond in conditions]
    return handles, labels


def summary_figure_height(
    n_conditions, monkeys=('F', 'N'), inches_per_unit=0.55, margin=3.5,
    monkey_row_gap=None, condition_group_gap=None,
):
    """
    Suggested figure height (inches) for a standalone asterisk-summary figure,
    given how many condition rows it stacks. Scales with the same
    monkey_row_gap / condition_group_gap used by draw_asterisk_summary, so
    the figure grows/shrinks along with whatever spacing you set there.
    """
    monkey_row_gap = MONKEY_ROW_GAP if monkey_row_gap is None else monkey_row_gap
    condition_group_gap = CONDITION_GROUP_GAP if condition_group_gap is None else condition_group_gap
    n_monkeys = len(monkeys)
    total_span = n_conditions * (n_monkeys - 1) * monkey_row_gap + (n_conditions - 1) * condition_group_gap
    return margin + inches_per_unit * total_span


# --- Row spacing: the two knobs to tune the layout ---
# MONKEY_ROW_GAP: vertical distance between a condition's two monkey rows (F, N).
# CONDITION_GROUP_GAP: vertical distance between the last monkey row of one
#   condition and the first monkey row of the next condition.
# Increase CONDITION_GROUP_GAP relative to MONKEY_ROW_GAP to pull conditions
# further apart while keeping each condition's own F/N pair close together.
MONKEY_ROW_GAP = 0.7
CONDITION_GROUP_GAP = 2.2


def get_asterisks(p_val):
    if p_val is None:
        return ''
    if p_val < 0.001:
        return '***'
    elif p_val < 0.01:
        return '**'
    elif p_val < 0.05:
        return '*'
    return ''


def draw_asterisk_summary(
    ax,
    conditions,
    step_size,
    onset_ms=100,
    monkeys=('F', 'N'),
    pre_color='grey',
    post_color='#1f77b4',
    onset_color='red',
    fontsize=13,
    monkey_row_gap=MONKEY_ROW_GAP,
    condition_group_gap=CONDITION_GROUP_GAP,
    monkey_colors=DEFAULT_MONKEY_COLORS,
    group_bg_alpha=0.15,
    group_pad=0.3,
):
    """
    ax: a single matplotlib Axes (one per ROI) to draw the summary panel into.
    conditions: list of dicts, each already sliced down to one ROI:
        {
          'label': str,                                # e.g. "Pearson-built, Spearman-compared"
          'color': str,                                 # hex or named color
          'data': {monkey: {window_id: p_val}},
        }
    step_size: sliding-window step size in ms, to convert window_id -> ms.
    monkey_row_gap / condition_group_gap: see module-level MONKEY_ROW_GAP /
        CONDITION_GROUP_GAP for what each controls.
    group_pad: vertical padding (in row units) added around a condition's
        row-pair when drawing its background band.
    """
    yticks, ytick_labels, ytick_colors = [], [], []
    all_x = []

    # Build row y-positions with a cursor: monkey_row_gap between the two
    # monkey rows of one condition, condition_group_gap between conditions.
    row_positions = []  # list of (condition, monkey, y)
    cursor = 0.0
    for cond_idx, cond in enumerate(conditions):
        for m_idx, monkey in enumerate(monkeys):
            if row_positions:
                gap = monkey_row_gap if m_idx != 0 else condition_group_gap
                cursor -= gap
            row_positions.append((cond, monkey, cursor))

    top_y = row_positions[0][2]
    bottom_y = row_positions[-1][2]

    # Group row y-positions by condition (by identity), for the background
    # band drawn behind each condition's row-pair below.
    # axhspan uses axes-fraction x-coordinates by default, so it always spans
    # the full plot width regardless of the eventual x-limits.
    for cond in conditions:
        ys = [y for c, m, y in row_positions if c is cond]
        y_lo, y_hi = min(ys) - monkey_row_gap / 2 - group_pad, max(ys) + monkey_row_gap / 2 + group_pad
        ax.axhspan(y_lo, y_hi, color=cond['color'], alpha=group_bg_alpha, zorder=0)

    all_window_ids = []
    for cond, monkey, row_y in row_positions:
        yticks.append(row_y)
        ytick_labels.append(monkey)
        ytick_colors.append(monkey_colors.get(monkey, 'black'))

        pvals_by_window = cond['data'].get(monkey, {})
        # Track every window this (condition, monkey) has data for, regardless
        # of significance, so the x-axis range reflects the full sliding-window
        # span rather than just wherever the last significant asterisk happens
        # to land (which can differ a lot between monkeys/ROIs/conditions).
        all_window_ids.extend(pvals_by_window.keys())
        for window_id, p in pvals_by_window.items():
            ast = get_asterisks(p)
            if not ast:
                continue
            x = window_id * step_size
            all_x.append(x)
            # rotation=90 stacks multi-character "***" vertically, matching
            # the pillar-style asterisks used in the main line plots above.
            ax.text(
                x, row_y, ast, color=monkey_colors.get(monkey, 'black'),
                ha='center', va='center', rotation=90, fontsize=fontsize, fontweight='bold',
                zorder=2,
            )

    ax.set_yticks(yticks)
    ax.set_yticklabels(ytick_labels, fontsize=8)
    for tick, color in zip(ax.get_yticklabels(), ytick_colors):
        tick.set_color(color)

    if all_window_ids:
        x_max = max(all_window_ids) * step_size
    else:
        x_max = onset_ms + step_size

    # Timeline + onset arrow are placed well below the lowest asterisk row
    # so they never collide with the stacked asterisks above.
    line_y = bottom_y - condition_group_gap
    arrow_tail_y = line_y - 1.1
    text_y = line_y - 1.3
    ax.set_ylim(text_y - 0.6, top_y + monkey_row_gap)

    # Dashed vertical guide line through the whole panel (asterisk rows +
    # timeline) so stimulus onset is easy to spot at a glance, not just at
    # the timeline itself. Drawn behind the asterisks (low zorder).
    ax.axvline(x=onset_ms, color=onset_color, linestyle='--', linewidth=1.5, alpha=0.6, zorder=0)

    ax.plot([0, onset_ms], [line_y, line_y], color=pre_color, linewidth=4, solid_capstyle='butt')
    ax.plot([onset_ms, x_max], [line_y, line_y], color=post_color, linewidth=4, solid_capstyle='butt')
    # arrow points UP into the timeline from below, keeping the tail (and the
    # "stim onset" text under it) clear of the asterisk rows above the line.
    ax.annotate(
        '', xy=(onset_ms, line_y - 0.1), xytext=(onset_ms, arrow_tail_y),
        arrowprops=dict(arrowstyle='-|>', color=onset_color, lw=2),
    )
    ax.text(
        onset_ms, text_y, 'stim onset', color=onset_color,
        ha='center', va='top', fontsize=9, fontweight='bold',
    )

    ax.set_xlim(0, x_max)
    ax.set_xlabel('Window Start Time (ms)', fontsize=11)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='x', linestyle='--', alpha=0.4)
