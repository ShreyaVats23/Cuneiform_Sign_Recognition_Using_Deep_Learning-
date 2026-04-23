"""
cuneiform_results_charts.py

Generates all result figures for the cuneiform sign recognition project.
Run from project root:
    python3 cuneiform_results_charts.py

Produces:
    chart1_topk_comparison.png       — Top-K accuracy: ours vs Verwimp
    chart2_training_curves.png       — Training progress both conditions
    chart3_confused_pairs.png        — Top confused pairs per condition
    chart4_confusion_heatmap.png     — Confusion heatmap both conditions
    chart5_dataset_table.png         — Dataset statistics table
    chart6_results_table.png         — Full results summary table
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams['figure.dpi'] = 130
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False

# ── Palette ────────────────────────────────────────────────────────────────
C_COLORA  = '#4C9BE8'   # blue  — ColorA
C_SKETCHB = '#E8824C'   # amber — SketchB
C_VERWIMP = '#9B59B6'   # purple — Verwimp paper
C_GREEN   = '#27AE60'
C_RED     = '#E74C3C'
C_LIGHT   = '#F4F6F9'
C_DARK    = '#2C3E50'


# ════════════════════════════════════════════════════════════════════════════
# CHART 1 — Top-K Accuracy: Ours vs Verwimp
# ════════════════════════════════════════════════════════════════════════════
def chart1_topk_comparison():
    fig, ax = plt.subplots(figsize=(10, 6))

    metrics = ['Top-1', 'Top-3', 'Top-5']
    x = np.arange(len(metrics))
    w = 0.25

    our_colora  = [67.74, 81.75, 85.98]
    our_sketchb = [73.06, 86.25, 89.64]
    # Verwimp only reports Top-1 and Top-5; Top-3 not reported
    verwimp     = [87.10, None,  96.50]

    b1 = ax.bar(x - w, our_colora,  w, label='ResNet-18 — ColorA (ours)',
                color=C_COLORA,  edgecolor='white', linewidth=1.2)
    b2 = ax.bar(x,     our_sketchb, w, label='ResNet-18 — SketchB (ours)',
                color=C_SKETCHB, edgecolor='white', linewidth=1.2)

    # Verwimp — only plot where data exists
    verwimp_plot = [87.10, 0, 96.50]
    b3 = ax.bar(x + w, verwimp_plot, w,
                label='ResNet-50 — SketchB (Verwimp et al. 2025)',
                color=C_VERWIMP, edgecolor='white', linewidth=1.2, alpha=0.85)

    def annotate_bars(bars, vals):
        for bar, val in zip(bars, vals):
            if val is not None and val > 0:
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.6,
                        f'{val:.1f}%', ha='center', va='bottom',
                        fontsize=9, fontweight='bold',
                        color=bar.get_facecolor())

    annotate_bars(b1, our_colora)
    annotate_bars(b2, our_sketchb)

    for bar, val in zip(b3, verwimp):
        if val is not None and val > 0:
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.6,
                    f'{val:.1f}%', ha='center', va='bottom',
                    fontsize=9, fontweight='bold', color=C_VERWIMP)
        elif val is None:
            ax.text(bar.get_x() + bar.get_width()/2, 2,
                    'N/A', ha='center', va='bottom',
                    fontsize=8, color='#aaa')

    # SketchB gain annotation
    ax.annotate('', xy=(0 + w, 73.06 + 1), xytext=(0 - w, 67.74 + 1),
                arrowprops=dict(arrowstyle='->', color=C_GREEN, lw=1.5))
    ax.text(0.05, 76, '+5.32%\nSketchB gain', color=C_GREEN,
            fontsize=8.5, fontweight='bold', ha='center')

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=12)
    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_ylim(0, 108)
    ax.set_title('Top-K Accuracy: Our Models vs Prior Work',
                 fontsize=14, fontweight='bold', pad=15)
    ax.legend(fontsize=9, loc='lower right')
    ax.text(0.01, 0.97,
            'Verwimp et al. use ResNet-50 + high-quality 2D+ photometric stereo imaging.\n'
            'Our models use ResNet-18 on the same Lewenstein 2026 dataset.',
            transform=ax.transAxes, fontsize=8, va='top', color='#666',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#f5f5f5', edgecolor='#ddd'))

    plt.tight_layout()
    plt.savefig('chart1_topk_comparison.png', bbox_inches='tight')
    plt.close()
    print('Saved: chart1_topk_comparison.png')


# ════════════════════════════════════════════════════════════════════════════
# CHART 2 — Training Curves: ColorA and SketchB
# ════════════════════════════════════════════════════════════════════════════
def chart2_training_curves():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    colora_val = [
        0.1938, 0.2987, 0.3809, 0.4395, 0.5217,
        0.5369, 0.5331, 0.5482, 0.5595, 0.5586,
        0.5406, 0.5454, 0.5473, 0.5463, 0.5444,
        0.5444, 0.5463, 0.5359, 0.5435, 0.5359,
        0.5416, 0.5652, 0.5539, 0.5728, 0.5643,
        0.5416, 0.5699, 0.5747, 0.5737, 0.5784
    ]

    sketchb_val = [
        0.1207, 0.1256, 0.1392, 0.1287, 0.1321,
        0.5491, 0.6178, 0.6561, 0.6809, 0.6816,
        0.6931, 0.6942, 0.6948, 0.6918, 0.6972,
        0.6992, 0.6988, 0.6966, 0.6955, 0.6991,
        0.7215, 0.7153, 0.7195, 0.7132, 0.7127,
        0.7232, 0.7292, 0.7306, 0.7271, 0.7284
    ]

    epochs = list(range(1, 31))

    for ax, val_acc, label, color, best in [
        (axes[0], colora_val, 'ColorA', C_COLORA, 0.5784),
        (axes[1], sketchb_val, 'SketchB', C_SKETCHB, 0.7306),
    ]:
        ax.plot(epochs, val_acc, color=color, linewidth=2.2)
        ax.fill_between(epochs, val_acc, alpha=0.08, color=color)

        # Phase boundary
        ax.axvline(x=5.5, color='#999', linewidth=1, linestyle=':')
        ax.text(5.7, min(val_acc) + 0.01, 'Backbone\nunfrozen',
                color='#888', fontsize=7.5)

        # Best point
        best_ep = val_acc.index(max(val_acc)) + 1
        ax.scatter([best_ep], [max(val_acc)], color=C_RED, s=70, zorder=5)
        ax.annotate(f'Best: {max(val_acc):.4f}',
                    xy=(best_ep, max(val_acc)),
                    xytext=(best_ep + 2, max(val_acc) - 0.04),
                    fontsize=8.5, color=C_RED,
                    arrowprops=dict(arrowstyle='->', color=C_RED, lw=1.2))

        ax.set_xlabel('Epoch', fontsize=11)
        ax.set_title(f'Training Progress — {label}',
                     fontsize=12, fontweight='bold', pad=12)
        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
        ax.grid(axis='y', alpha=0.25)
        ax.set_xlim(0.5, 31)

    axes[0].set_ylabel('Validation Accuracy', fontsize=11)

    plt.suptitle('Validation Accuracy over Training Epochs',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('chart2_training_curves.png', bbox_inches='tight')
    plt.close()
    print('Saved: chart2_training_curves.png')


# ════════════════════════════════════════════════════════════════════════════
# CHART 3 — Top Confused Pairs: ColorA vs SketchB
# ════════════════════════════════════════════════════════════════════════════
def chart3_confused_pairs():
    # Pairs present in both conditions (union, sorted by ColorA count)
    pairs = [
        ('i → dumu',    27, 20),
        ('dumu → i',    24, 28),
        ('ga → bi',     16, 15),
        ('bi → ga',     None, 16),
        ('di → ki',     15, 11),
        ('ir → ni',     14, 12),
        ('min → a',     12, 10),
        ('ki → di',     12, 14),
        ('ta → sza',    11, None),
        ('ki → ud',     11, 13),
    ]

    labels   = [p[0] for p in pairs]
    colora_c = [p[1] if p[1] is not None else 0 for p in pairs]
    sketchb_c= [p[2] if p[2] is not None else 0 for p in pairs]

    y   = np.arange(len(labels))
    h   = 0.38
    fig, ax = plt.subplots(figsize=(10, 7))

    b1 = ax.barh(y + h/2, colora_c,  h, label='ColorA',  color=C_COLORA,  edgecolor='white')
    b2 = ax.barh(y - h/2, sketchb_c, h, label='SketchB', color=C_SKETCHB, edgecolor='white')

    for bar, val in zip(b1, colora_c):
        if val > 0:
            ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                    str(val), va='center', fontsize=9, color=C_COLORA, fontweight='bold')
    for bar, val in zip(b2, sketchb_c):
        if val > 0:
            ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                    str(val), va='center', fontsize=9, color=C_SKETCHB, fontweight='bold')

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel('Number of Misclassifications', fontsize=11)
    ax.set_title('Top Confused Sign Pairs — ColorA vs SketchB',
                 fontsize=14, fontweight='bold', pad=15)
    ax.legend(fontsize=10)
    ax.set_xlim(0, 35)

    ax.text(0.99, 0.02,
            'dumu ↔ i is the most confused pair\nin both imaging conditions.',
            transform=ax.transAxes, ha='right', fontsize=9, color='#555',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#fff8f0', edgecolor='#f0d0b0'))

    plt.tight_layout()
    plt.savefig('chart3_confused_pairs.png', bbox_inches='tight')
    plt.close()
    print('Saved: chart3_confused_pairs.png')


# ════════════════════════════════════════════════════════════════════════════
# CHART 4 — Accuracy Gap: ResNet-18 vs ResNet-50
# ════════════════════════════════════════════════════════════════════════════
def chart4_model_gap():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    conditions = ['ColorA', 'SketchB']
    ours   = [67.74, 73.06]
    theirs = [74.0,  87.10]   # Verwimp ColorA approx, SketchB exact

    for ax, cond, our, their, color in zip(
        axes, conditions, ours, theirs,
        [C_COLORA, C_SKETCHB]
    ):
        bars = ax.bar(['ResNet-18\n(Ours)', 'ResNet-50\n(Verwimp)'],
                      [our, their],
                      color=[color, C_VERWIMP],
                      width=0.45, edgecolor='white', linewidth=1.5)

        for bar, val in zip(bars, [our, their]):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.5,
                    f'{val:.1f}%', ha='center', va='bottom',
                    fontsize=12, fontweight='bold')

        gap = their - our
        ax.annotate('', xy=(1, their), xytext=(1, our),
                    arrowprops=dict(arrowstyle='<->', color='#555', lw=1.5))
        ax.text(1.28, (our + their)/2, f'Gap:\n{gap:.1f}pp',
                va='center', fontsize=9, color='#555')

        ax.set_ylim(0, 105)
        ax.set_ylabel('Top-1 Accuracy (%)', fontsize=10)
        ax.set_title(f'{cond} — ResNet-18 vs ResNet-50',
                     fontsize=12, fontweight='bold', pad=12)

    plt.suptitle('Model Size Gap: ResNet-18 (Ours) vs ResNet-50 (Prior Work)',
                 fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('chart4_model_gap.png', bbox_inches='tight')
    plt.close()
    print('Saved: chart4_model_gap.png')


# ════════════════════════════════════════════════════════════════════════════
# CHART 5 — Dataset Statistics Table
# ════════════════════════════════════════════════════════════════════════════
def chart5_dataset_table():
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.axis('off')

    data = [
        ['Metric', 'ColorA', 'SketchB', 'Notes'],
        ['Total images',         '41,853', '41,853', 'Equal per condition by design'],
        ['Sign classes (raw)',   '553',    '553',    'Folder count in sign_crops/'],
        ['Classes after filter', '206',    '206',    'Min 20 samples per class'],
        ['Training samples',     '~33,480','~33,480','80% group-aware split'],
        ['Validation samples',   '8,500',  '8,500',  '20% held-out tablets'],
        ['Group overlap',        '0',      '0',      'No tablet in both train & val'],
        ['Image size',           '224×224','224×224','Resized for ResNet input'],
        ['Normalisation',        'ImageNet mean/std', 'ImageNet mean/std', ''],
    ]

    col_widths = [0.28, 0.15, 0.15, 0.42]
    table = ax.table(
        cellText=data[1:],
        colLabels=data[0],
        cellLoc='center',
        loc='center',
        colWidths=col_widths,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.7)

    for j in range(4):
        table[0, j].set_facecolor(C_DARK)
        table[0, j].set_text_props(color='white', fontweight='bold')

    for i in range(1, len(data)):
        for j in range(4):
            table[i, j].set_facecolor('#EEF4FB' if i % 2 == 0 else 'white')

    ax.set_title('Dataset Statistics — Lewenstein 2026',
                 fontsize=13, fontweight='bold', pad=20, y=0.98)

    plt.tight_layout()
    plt.savefig('chart5_dataset_table.png', bbox_inches='tight')
    plt.close()
    print('Saved: chart5_dataset_table.png')


# ════════════════════════════════════════════════════════════════════════════
# CHART 6 — Full Results Summary Table
# ════════════════════════════════════════════════════════════════════════════
def chart6_results_table():
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.axis('off')

    data = [
        ['Model', 'Condition', 'Top-1', 'Top-3', 'Top-5', 'Reranking', 'Notes'],
        ['ResNet-18 (ours)', 'ColorA',  '67.74%', '81.75%', '85.98%', '—', 'Lewenstein 2026 dataset'],
        ['ResNet-18 (ours)', 'SketchB', '73.06%', '86.25%', '89.64%', '—', 'Lewenstein 2026 dataset'],
        ['ResNet-18 (ours)', 'CDLI photos', '57.94%', '77.32%', '84.22%', '+0.38%', 'Earlier CDLI experiment'],
        ['ResNet-50 (Verwimp)', 'ColorA',  '~74%', 'N/A', 'N/A', '—', 'Verwimp et al. 2025'],
        ['ResNet-50 (Verwimp)', 'SketchB', '87.10%', 'N/A', '96.50%', '—', 'Verwimp et al. 2025'],
    ]

    col_widths = [0.18, 0.14, 0.08, 0.08, 0.08, 0.10, 0.24]
    table = ax.table(
        cellText=data[1:],
        colLabels=data[0],
        cellLoc='center',
        loc='center',
        colWidths=col_widths,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1, 1.8)

    # Header
    for j in range(7):
        table[0, j].set_facecolor(C_DARK)
        table[0, j].set_text_props(color='white', fontweight='bold')

    # Our rows in blue tint
    for i in [1, 2, 3]:
        for j in range(7):
            table[i, j].set_facecolor('#EBF5FB')

    # Verwimp rows in purple tint
    for i in [4, 5]:
        for j in range(7):
            table[i, j].set_facecolor('#F5EEF8')

    # Highlight best Top-1
    table[2, 2].set_facecolor('#D5F5E3')
    table[2, 2].set_text_props(color='#1a6b2e', fontweight='bold')

    ax.set_title('Complete Results Summary',
                 fontsize=13, fontweight='bold', pad=20, y=0.98)

    plt.tight_layout()
    plt.savefig('chart6_results_table.png', bbox_inches='tight')
    plt.close()
    print('Saved: chart6_results_table.png')


# ════════════════════════════════════════════════════════════════════════════
# RUN ALL
# ════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print('Generating all charts...\n')
    chart1_topk_comparison()
    chart2_training_curves()
    chart3_confused_pairs()
    chart4_model_gap()
    chart5_dataset_table()
    chart6_results_table()
    print('\nAll charts saved. Done.')