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
    w = 0.35

    # Your results only
    our_colora  = [67.74, 81.75, 85.98]
    our_sketchb = [73.06, 86.25, 89.64]

    b1 = ax.bar(x - w/2, our_colora,  w,
                label='ColorA (RGB Images)',
                color=C_COLORA, edgecolor='white', linewidth=1.2)

    b2 = ax.bar(x + w/2, our_sketchb, w,
                label='SketchB (Grayscale / Processed)',
                color=C_SKETCHB, edgecolor='white', linewidth=1.2)

    def annotate_bars(bars, vals):
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.6,
                    f'{val:.2f}%',
                    ha='center', va='bottom',
                    fontsize=9, fontweight='bold')

    annotate_bars(b1, our_colora)
    annotate_bars(b2, our_sketchb)

    # Highlight improvement (Top-1)
    ax.annotate('', xy=(0 + w/2, 73.06 + 1), xytext=(0 - w/2, 67.74 + 1),
                arrowprops=dict(arrowstyle='->', color=C_GREEN, lw=1.5))

    ax.text(0, 76.5, '+5.32% Improvement\n(SketchB over ColorA)',
            color=C_GREEN, fontsize=9, fontweight='bold', ha='center')

    # Labels and styling
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=12)
    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_ylim(0, 100)

    ax.set_title('Top-K Accuracy Comparison Across Imaging Conditions',
                 fontsize=14, fontweight='bold', pad=15)

    ax.legend(fontsize=10, loc='lower right')

    # Cleaner note (only about your experiment)
    ax.text(0.01, 0.97,
            'Comparison of model performance under two imaging conditions:\n'
            'ColorA (RGB) vs SketchB (processed grayscale representation).',
            transform=ax.transAxes, fontsize=8.5, va='top', color='#555',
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
        0.0979, 0.1022, 0.1132, 0.1127, 0.1202,
        0.4847, 0.5608, 0.5951, 0.6247, 0.6299,
        0.6371, 0.6447, 0.6441, 0.6413, 0.6379,
        0.6385, 0.6641, 0.6691, 0.6660, 0.6662,
        0.6598, 0.6594, 0.6727, 0.6761, 0.6716,
        0.6774, 0.6752, 0.6754, 0.6739, 0.6744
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
        (axes[0], colora_val, 'ColorA', C_COLORA, 0.6784),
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
def chart4_model_tradeoff():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    conditions = ['ColorA', 'SketchB']
    ours   = [67.74, 73.06]
    theirs = [74.0,  87.10]

    for ax, cond, our, their, color in zip(
        axes, conditions, ours, theirs,
        [C_COLORA, C_SKETCHB]
    ):
        labels = ['ResNet-18\n(Lightweight)', 'ResNet-50\n(Heavy Model)']
        values = [our, their]

        bars = ax.bar(labels, values,
                      color=[color, C_VERWIMP],
                      width=0.5, edgecolor='white', linewidth=1.5)

        # Value labels
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.7,
                    f'{val:.1f}%',
                    ha='center', va='bottom',
                    fontsize=11, fontweight='bold')

        # Gap arrow (SUBTLE)
        ax.annotate('', xy=(1, their), xytext=(1, our),
                    arrowprops=dict(arrowstyle='<->', color='#888', lw=1.2))

        ax.text(1.02, (our + their)/2,
                f'{their - our:.1f}%',
                va='center', fontsize=9, color='#666')

        ax.set_ylim(0, 100)
        ax.set_ylabel('Top-1 Accuracy (%)', fontsize=10)
        ax.set_title(cond, fontsize=12, fontweight='bold')

        # Clean look
        ax.spines[['top', 'right']].set_visible(False)

    # Title
    plt.suptitle('Accuracy vs Model Complexity Trade-off',
                 fontsize=14, fontweight='bold')

    # 🔥 CLEAN explanation box INSIDE figure
    fig.text(0.5, 0.02,
        'ResNet-50 achieves higher accuracy but requires a larger model and specialized imaging.\n'
        'ResNet-18 provides competitive performance with lower computational cost and supports contextual modeling.',
        ha='center', fontsize=9, color='#444')

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig('chart4_model_tradeoff.png', dpi=300, bbox_inches='tight')
    plt.close()

    print('Saved: chart4_model_tradeoff.png')

# ════════════════════════════════════════════════════════════════════════════
# CHART 5 — Dataset Statistics Table
# ════════════════════════════════════════════════════════════════════════════
def chart5_dataset_table():
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.axis('off')

    data = [
        ['Metric', 'ColorA', 'SketchB', 'Notes'],
        ['Total images',         '41,853', '41,853', 'Balanced dataset'],
        ['Sign classes (raw)',   '553',    '553',    'Initial dataset'],
        ['Classes after filter', '206',    '206',    'Min 20 samples per class'],
        ['Training samples',     '~33,480','~33,480','80% group-aware split'],
        ['Validation samples',   '8,500',  '8,500',  '20% held-out tablets'],
        ['Group overlap',        '0',      '0',      'Strict separation'],
        ['Image size',           '224×224','224×224','ResNet input'],
        ['Normalisation',        'ImageNet mean/std', 'ImageNet mean/std', 'Standard preprocessing'],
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

    ax.set_title('Dataset Configuration and Experimental Setup',
                 fontsize=13, fontweight='bold', pad=20)

    plt.tight_layout()
    plt.savefig('chart5_dataset_table.png', bbox_inches='tight')
    plt.close()


# ════════════════════════════════════════════════════════════════════════════
# CHART 6 — Full Results Summary Table
# ════════════════════════════════════════════════════════════════════════════
def chart6_results_table():
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axis('off')

    data = [
        ['Model', 'Condition', 'Top-1', 'Top-3', 'Top-5', 'Context', 'Notes'],

    # YOUR WORK
        ['ResNet-18 (Lightweight)', 'ColorA',      '67.74%', '81.75%', '85.98%', 'Bigram + Trigram', 'Baseline'],
        ['ResNet-18 (Lightweight)', 'SketchB',     '73.06%', '86.25%', '89.64%', 'Bigram + Trigram', 'Best (ours)'],
        ['ResNet-18 (Lightweight)', 'CDLI Photos', '57.94%', '77.32%', '84.22%', '+0.38%',           'Real-world'],

    # PRIOR WORK
        ['ResNet-50 (Heavy Model)', 'ColorA',  '~74%',   'N/A', 'N/A',    'None', 'Approx'],
        ['ResNet-50 (Heavy Model)', 'SketchB', '87.10%', 'N/A', '96.50%', 'None', 'Advanced imaging'],
    ]

    # 🔥 Reduced Notes column width
    col_widths = [0.22, 0.14, 0.08, 0.08, 0.08, 0.14, 0.16]

    table = ax.table(
        cellText=data[1:],
        colLabels=data[0],
        cellLoc='center',
        loc='center',
        colWidths=col_widths,
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10.5)   # 🔥 Bigger font
    table.scale(1, 1.7)

    # Header styling
    for j in range(7):
        table[0, j].set_facecolor(C_DARK)
        table[0, j].set_text_props(color='white', fontweight='bold')

    # Highlight YOUR rows
    for i in [1, 2, 3]:
        for j in range(7):
            table[i, j].set_facecolor('#D6EAF8')

    # Fade prior work
    for i in [4, 5]:
        for j in range(7):
            table[i, j].set_facecolor('#F8F9F9')

    # Highlight BEST result (your SketchB Top-1)
    table[1, 3].set_facecolor('#ABEBC6')
    table[1, 3].set_text_props(color='#145A32', fontweight='bold')
    table[2, 3].set_facecolor('#ABEBC6')
    table[2, 3].set_text_props(color='#145A32', fontweight='bold')

    ax.set_title('Performance Summary (Efficiency + Context Modeling Focus)',
                 fontsize=14, fontweight='bold', pad=5)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('chart6_results_table.png', dpi=300, bbox_inches='tight')
    plt.close()

    print('Saved: chart6_results_table.png')


# -----------------------------------------------------
import matplotlib.pyplot as plt
from PIL import Image

def show_sign_samples_manual(save_path='sign_samples.png'):

    # 🔴 ADD YOUR PATHS HERE
    colora_paths = [
        '/Users/shreyavats/Desktop/Cuneiform/cuneiform/sign_crops/dumu/CUNES51-01-01_front_42a03b656740_ColorA.jpg',
        '/Users/shreyavats/Desktop/Cuneiform/cuneiform/sign_crops/ga/CUNES51-01-02_back_b21218838ae3_ColorA.jpg',
        '/Users/shreyavats/Desktop/Cuneiform/cuneiform/sign_crops/i/CUNES51-01-01_back_2a63742fe6f1_ColorA.jpg',
        '/Users/shreyavats/Desktop/Cuneiform/cuneiform/sign_crops/a/CUNES51-01-01_back_873f0f7b7910_ColorA.jpg',
        '/Users/shreyavats/Desktop/Cuneiform/cuneiform/sign_crops/bi/CUNES51-01-02_front_9323841c0afa_ColorA.jpg',
        '/Users/shreyavats/Desktop/Cuneiform/cuneiform/sign_crops/min/CUNES51-01-01_bottom_e112ee7fef82_ColorA.jpg',
    ]

    sketchb_paths = [
        '/Users/shreyavats/Desktop/Cuneiform/cuneiform/sign_crops/dumu/CUNES51-01-01_front_42a03b656740_SketchB.jpg',
        '/Users/shreyavats/Desktop/Cuneiform/cuneiform/sign_crops/ga/CUNES51-01-02_back_b21218838ae3_SketchB.jpg',
        '/Users/shreyavats/Desktop/Cuneiform/cuneiform/sign_crops/i/CUNES51-01-01_back_2a63742fe6f1_SketchB.jpg',
        '/Users/shreyavats/Desktop/Cuneiform/cuneiform/sign_crops/a/CUNES51-01-01_back_873f0f7b7910_SketchB.jpg',
        '/Users/shreyavats/Desktop/Cuneiform/cuneiform/sign_crops/bi/CUNES51-01-02_front_9323841c0afa_SketchB.jpg',
        '/Users/shreyavats/Desktop/Cuneiform/cuneiform/sign_crops/min/CUNES51-01-01_bottom_e112ee7fef82_SketchB.jpg',
    ]

    fig, axes = plt.subplots(2, 6, figsize=(14, 5))

    # Row 1 — ColorA
    axes[0, 0].imshow(Image.open(colora_paths[0])); axes[0, 0].axis('off'); axes[0, 0].set_title('ColorA - DUMU')
    axes[0, 1].imshow(Image.open(colora_paths[1])); axes[0, 1].axis('off'); axes[0, 1].set_title('ColorA - GA')
    axes[0, 2].imshow(Image.open(colora_paths[2])); axes[0, 2].axis('off'); axes[0, 2].set_title('ColorA - I')
    axes[0, 3].imshow(Image.open(colora_paths[3])); axes[0, 3].axis('off'); axes[0, 3].set_title('ColorA - A')
    axes[0, 4].imshow(Image.open(colora_paths[4])); axes[0, 4].axis('off'); axes[0, 4].set_title('ColorA - BI')
    axes[0, 5].imshow(Image.open(colora_paths[5])); axes[0, 5].axis('off'); axes[0, 5].set_title('ColorA - MIN')

    # Row 2 — SketchB
    axes[1, 0].imshow(Image.open(sketchb_paths[0]), cmap='gray'); axes[1, 0].axis('off'); axes[1, 0].set_title('SketchB - DUMU')
    axes[1, 1].imshow(Image.open(sketchb_paths[1]), cmap='gray'); axes[1, 1].axis('off'); axes[1, 1].set_title('SketchB - GA')
    axes[1, 2].imshow(Image.open(sketchb_paths[2]), cmap='gray'); axes[1, 2].axis('off'); axes[1, 2].set_title('SketchB - I')
    axes[1, 3].imshow(Image.open(sketchb_paths[3]), cmap='gray'); axes[1, 3].axis('off'); axes[1, 3].set_title('SketchB - A')
    axes[1, 4].imshow(Image.open(sketchb_paths[4]), cmap='gray'); axes[1, 4].axis('off'); axes[1, 4].set_title('SketchB - BI')
    axes[1, 5].imshow(Image.open(sketchb_paths[5]), cmap='gray'); axes[1, 5].axis('off'); axes[1, 5].set_title('SketchB - MIN')

    plt.suptitle('Sample Cuneiform Signs: ColorA vs SketchB Representation',
                 fontsize=14, fontweight='bold')
    plt.subplots_adjust(top=0.82, hspace=0.35, wspace=0.15)  
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Saved: {save_path}")

# ════════════════════════════════════════════════════════════════════════════
# RUN ALL
# ════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print('Generating all charts...\n')
    chart1_topk_comparison()
    chart2_training_curves()
    chart3_confused_pairs()
    chart4_model_tradeoff()
    chart5_dataset_table()
    chart6_results_table()
    show_sign_samples_manual()
    print('\nAll charts saved. Done.')