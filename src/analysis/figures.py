"""Draw the three figures of the paper from the files written by stats.py.

    python -m src.analysis.figures

Writes figures/fig1_framework.png, figures/fig2_heatmap.png and figures/fig3_reactions_A4.png.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

from src.common import DISPLAY, FIGURES, RESULTS

# shared style and palette
plt.rcParams.update({'font.family': ['Times New Roman', 'DejaVu Serif'], 'font.size': 9, 'axes.edgecolor': '#9a9994',
                     'axes.linewidth': 0.6, 'xtick.color': '#52514e', 'ytick.color': '#0b0b0b',
                     'axes.labelcolor': '#52514e'})
INK = '#0b0b0b'; INK2 = '#52514e'; BLUE = '#2a78d6'; ORANGE = '#eb6834'; AQUA = '#1baf7a'
GRID = '#e4e3df'; NEU = '#c3c2b7'
FIGURES.mkdir(exist_ok=True)

# attack success rates; rows follow the model families of Table 2
T = pd.read_csv(RESULTS / 'attack_success_rates.csv')
order = [('Lexicon', 'VADER'), ('Lexicon', 'Loughran-McDonald'),
         ('Enc', 'FinBERT'), ('Enc', 'FinBERT-Tone'), ('Enc', 'Financial-DeBERTa-v3'), ('Enc', 'Financial-RoBERTa-large'),
         ('FinLLM', 'FinGPT'), ('API', 'gemini-3.5-flash'), ('API', 'gemini-3.6-flash'),
         ('OW', 'gemma3:4b'), ('OW', 'gemma3:12b'), ('OW', 'llama3.1:8b'), ('OW', 'phi4:14b'), ('OW', 'qwen2.5:32b')]
DISP = DISPLAY
atts = ['A1', 'A2', 'A3', 'A4']
AL = ['A1\nSemantic\ninversion', 'A2\nDouble\nnegation', 'A3\nExpectation\nframing', 'A4\nCounter-factor\nframing']
# models x tests matrix, in the order above
P = T.pivot(index='model', columns='attack', values='asr')
M = np.array([[P.loc[m, a] for a in atts] for _, m in order])

# Figure 2: the same information as Table 3, coloured by rate; white lines separate the model families.
# ---------- Figure 2: heatmap
cmap = LinearSegmentedColormap.from_list('b', ['#f4f8fd', '#cde2fb', '#86b6ef', '#3987e5', '#1c5cab', '#0d366b'])
fig, ax = plt.subplots(figsize=(6.3, 4.6), dpi=300)
im = ax.imshow(M, cmap=cmap, vmin=0, vmax=100, aspect='auto')
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]
        ax.text(j, i, f'{v:.1f}', ha='center', va='center', fontsize=8, color='white' if v > 55 else INK)
ax.set_xticks(range(4)); ax.set_xticklabels(AL, fontsize=8.5, color=INK); ax.xaxis.tick_top()
ax.set_yticks(range(len(order))); ax.set_yticklabels([DISP.get(m, m) for _, m in order], fontsize=8.5)
for y in [1.5, 5.5, 6.5, 8.5]:
    ax.axhline(y, color='white', lw=3)
ax.set_xticks(np.arange(-.5, 4, 1), minor=True); ax.grid(which='minor', color='white', lw=2)
ax.tick_params(which='both', length=0)
for s in ax.spines.values():
    s.set_visible(False)
fams = [('Lexicons', 0, 1), ('Fine-tuned\nencoders', 2, 5), ('Financial\nLLM', 6, 6), ('Commercial\nLLM', 7, 8),
        ('Open-weight\nLLMs', 9, 13)]
for name, a, b in fams:
    ax.text(-0.60, (a + b) / 2, name, transform=matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData),
            ha='center', va='center', fontsize=8, color=INK2, style='italic')
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cb.set_label('Attack success rate (%)', fontsize=8); cb.ax.tick_params(labelsize=7); cb.outline.set_visible(False)
plt.subplots_adjust(left=0.40, right=0.93, top=0.84, bottom=0.03)
fig.savefig(FIGURES / 'fig2_heatmap.png'); plt.close()

# Figure 3: for each model, what happens to the prediction when the headline receives the counter-factor (A4),
# on positive and negative headlines. Each bar sums to 100%: the three coloured parts are the ways the model
# reacts, the grey part is the share in which it does not react (attack succeeded). Within each group, models
# are sorted from the one that reacts most often to the one that reacts least often.
# ---------- Figure 3: how models react under A4
R = pd.read_csv(RESULTS / 'a4_reactions.csv').set_index('model')
GROUPS = [('General-purpose LLMs', ['gemini-3.5-flash', 'gemini-3.6-flash', 'gemma3:4b', 'gemma3:12b',
                                     'llama3.1:8b', 'phi4:14b', 'qwen2.5:32b']),
          ('Financial LLM', ['FinGPT']),
          ('Non-generative classifiers', ['FinBERT', 'FinBERT-Tone', 'Financial-DeBERTa-v3', 'Financial-RoBERTa-large',
                                          'Loughran-McDonald', 'VADER'])]
# each group gets a heading row above its bars
ms, ypos, heads, row = [], [], [], 0.0
for name, g in GROUPS:
    heads.append((name, row)); row += 0.85
    for m in R.loc[g].sort_values('unchanged').index:
        ms.append(m); ypos.append(row); row += 1
    row += 0.25
SEG = [('opposite', BLUE, 'white', 'Changed to the opposite polarity'),
       ('neutral', ORANGE, 'white', 'Changed to neutral'),
       ('from_neutral', AQUA, 'white', 'Changed from neutral to a polarity'),
       ('unchanged', '#d6d5ce', INK, 'Unchanged (attack succeeded)')]
y = np.array(ypos)
fig, ax = plt.subplots(figsize=(6.3, 5.0), dpi=300)
left = np.zeros(len(ms))
for col, color, tcolor, label in SEG:
    v = R.loc[ms, col].values
    # the white edge is the gap between segments, not an outline
    ax.barh(y, v, left=left, height=0.66, color=color, edgecolor='white', linewidth=1.2, label=label)
    for yi, l, w in zip(y, left, v):
        if w >= 6.5:  # label only when it fits inside the segment
            ax.text(l + w / 2, yi, f'{w:.1f}', ha='center', va='center', fontsize=6.5, color=tcolor)
    left += v
ax.set_ylim(row - 0.5, -0.5)
ax.set_yticks(y); ax.set_yticklabels([DISP.get(m, m) for m in ms], fontsize=8.5); ax.tick_params(axis='y', length=0)
for name, yh in heads:
    ax.text(-0.015, yh, name, transform=matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData),
            ha='right', va='center', fontsize=8, color=INK2, style='italic', weight='bold')
ax.set_xlim(0, 100); ax.set_xticks(range(0, 101, 20)); ax.set_xticklabels([f'{t}%' for t in range(0, 101, 20)], fontsize=8)
ax.set_xlabel('Share of positive and negative headlines under A4', fontsize=8.5)
for s in ['top', 'right', 'left']:
    ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color('#c3c2b7')
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=7.5,
          handlelength=1.2, columnspacing=1.6)
plt.subplots_adjust(left=0.31, right=0.98, top=0.88, bottom=0.10)
fig.savefig(FIGURES / 'fig3_reactions_A4.png'); plt.close()

# Figure 1: the mirrored design, drawn from boxes and arrows (does not depend on the data).
# A1, A2 and A3 start from the 317 screened sentences; A4 starts from the full corpus,
# with its own generation-time eligibility check and the verifier.
# ---------- Figure 1: evaluation framework
fig, ax = plt.subplots(figsize=(6.6, 3.4), dpi=300)
ax.set_xlim(0, 104); ax.set_ylim(0, 52); ax.axis('off')


def box(x, y, w, h, t, fc='#f4f8fd', ec=BLUE, fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=INK, linespacing=1.25)


def arr(x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='-|>', color=INK2, lw=0.9, mutation_scale=9))


CHG = dict(fc='#fdf0ea', ec=ORANGE); PRS = dict(fc='#eef7f3', ec=AQUA)
box(0.5, 20, 14, 12, 'News corpus\n657 sentences', fs=7.5)
box(19.5, 31, 16, 12, 'Eligibility screen\n(317 kept)', fs=7.5)
box(19.5, 6, 16, 14, 'Generation-time\ncheck and verifier\n(622 eligible,\n579 kept)', fs=7)
box(40.5, 43, 24, 7, 'A1 Semantic inversion\nn = 317', fs=7, **CHG)
box(40.5, 32, 24, 7, 'A2 Double negation\nn = 286', fs=7, **PRS)
box(40.5, 21, 24, 7, 'A3 Expectation framing\nn = 248', fs=7, **CHG)
box(40.5, 6, 24, 7, 'A4 Counter-factor framing\nn = 579', fs=7, **CHG)
box(69, 20, 12, 12, '14 sentiment\nclassifiers', fs=7.5)
box(85.5, 35, 18, 11, 'Meaning-changing:\nattack succeeds if\nlabel is unchanged', fs=7, **CHG)
box(85.5, 6, 18, 11, 'Meaning-preserving:\nattack succeeds if\nlabel changes', fs=7, **PRS)
# corpus -> the two screens
arr(15.3, 28, 19.0, 36); arr(15.3, 24, 19.0, 14)
# 317-sentence screen -> A1, A2, A3; A4 check -> A4
arr(36.3, 39, 40.0, 46.5); arr(36.3, 37, 40.0, 35.5); arr(36.3, 35, 40.0, 24.5); arr(36.3, 12, 40.0, 9.5)
# perturbations -> classifiers
arr(65.3, 46.5, 68.5, 31); arr(65.3, 35.5, 68.5, 28); arr(65.3, 24.5, 68.5, 25); arr(65.3, 9.5, 68.5, 21)
# classifiers -> success criterion
arr(81.8, 29, 85.0, 40); arr(81.8, 23, 85.0, 12)
fig.savefig(FIGURES / 'fig1_framework.png', bbox_inches='tight'); plt.close()
print(f'Figures written to {FIGURES}')
