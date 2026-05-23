import matplotlib
matplotlib.use('Agg')  # 无显示器环境运行
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
from matplotlib.ticker import FormatStrFormatter
from matplotlib.font_manager import FontProperties
import sys

# 解决终端打印编码问题
if sys.platform.startswith('win'):
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# ─────────────────────────────────────────────────────────────
# 1. 字体检测与全局配置
# ─────────────────────────────────────────────────────────────
def _find_font(candidates: list[str]) -> str | None:
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return name
    return None

EN_CANDIDATES = ['Times New Roman', 'DejaVu Serif', 'FreeSerif', 'serif']
ZH_CANDIDATES = ['SimSun', 'STSong', 'SimHei', 'Microsoft YaHei', 'Arial Unicode MS']

en_font = _find_font(EN_CANDIDATES)
zh_font = _find_font(ZH_CANDIDATES)

if not en_font or not zh_font:
    en_font = 'serif'
    zh_font = 'serif'

# 配置全局回退链：英文优先 -> 中文回退
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = [en_font, zh_font]
plt.rcParams['axes.unicode_minus'] = False

# 关键：设置数学字体集为 stix，使 \mathrm{} 输出正体罗马字
plt.rcParams['mathtext.fontset'] = 'stix'

BASE = 16
plt.rcParams['font.size'] = BASE
plt.rcParams['pdf.fonttype'] = 42  # 确保 PDF 字体嵌入

# ─────────────────────────────────────────────────────────────
# 2. 绘图核心函数
# ─────────────────────────────────────────────────────────────
def plot_dual_axis(
    x_labels, y1, y2,
    xlabel, y1label, y2label,
    y1_lim, y1_ticks,
    y2_lim, y2_ticks,
    filename,
    y1_color='#1f77b4', y2_color='#ff7f0e',
    legend_labels=('SWaT Dataset', 'WADI Dataset')
):
    x_pos = np.arange(len(x_labels))
    fig, ax1 = plt.subplots(figsize=(7, 6), dpi=300)

    # --- 左轴 (SWaT) ---
    line1, = ax1.plot(
        x_pos, y1, marker='*', markersize=12,
        linewidth=2.0, label=legend_labels[0], color=y1_color, zorder=3
    )
    ax1.set_ylim(*y1_lim)
    ax1.set_yticks(y1_ticks)
    ax1.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax1.set_ylabel(y1label, labelpad=10)

    # --- X轴 ---
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([str(v) for v in x_labels])
    ax1.set_xlabel(xlabel, labelpad=10)
    
    # 边框美化
    for spine in ax1.spines.values():
        spine.set_linewidth(1.2)

    # --- 右轴 (WADI) ---
    ax2 = ax1.twinx()
    line2, = ax2.plot(
        x_pos, y2, marker='o', markersize=9,
        linewidth=2.0, label=legend_labels[1], color=y2_color,
        linestyle='--', zorder=3
    )
    ax2.set_ylim(*y2_lim)
    ax2.set_yticks(y2_ticks)
    ax2.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax2.set_ylabel(y2label, labelpad=10)

    # --- 合并图例 ---
    lines = [line1, line2]
    labels = [l.get_label() for l in lines]
    ax1.legend(
        lines, labels,
        loc='upper center',
        bbox_to_anchor=(0.5, 1.15),
        frameon=True,
        ncol=2,
        columnspacing=1.0,
        edgecolor='#cccccc'
    )

    ax1.yaxis.grid(True, linestyle=':', linewidth=0.8, color='#aaaaaa', alpha=0.7)
    ax1.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(filename, bbox_inches='tight')
    print(f"File saved: {filename}")
    plt.close(fig)

# ─────────────────────────────────────────────────────────────
# 3. 敏感性分析图生成
# ─────────────────────────────────────────────────────────────

# 图1: L (历史窗口长度) 敏感性
L_labels = [10, 30, 50, 70, 90]
F1_SWaT_L = [0.57, 0.61, 0.8304, 0.80, 0.77]
F1_WADI_L = [0.53, 0.55, 0.58, 0.57, 0.56]

# 混合排版标签：中文宋体，英文正体罗马
lx_L = r'历史窗口长度 $\mathrm{L}$'
ly1_L = r'SWaT $\mathrm{F1}$分数 $\mathrm{(\%)}$'
ly2_L = r'WADI $\mathrm{F1}$分数 $\mathrm{(\%)}$'

plot_dual_axis(
    L_labels, F1_SWaT_L, F1_WADI_L,
    xlabel=lx_L, y1label=ly1_L, y2label=ly2_L,
    y1_lim=(0.50, 0.95), y1_ticks=[0.50, 0.60, 0.70, 0.80, 0.90],
    y2_lim=(0.52, 0.62), y2_ticks=[0.52, 0.54, 0.56, 0.58, 0.60],
    filename='window_sensitivity_analysis.pdf'
)

# 

# 图2: d_mlp (隐藏层维度) 敏感性
dmlp_labels = [64, 128, 256, 512]
F1_SWaT_d = [0.8246, 0.8304, 0.8291, 0.8237]
F1_WADI_d = [0.5724, 0.5779, 0.5801, 0.5792]

lx_d = r'隐藏层维度 $\mathrm{d_{\,mlp}}$'
ly1_d = r'SWaT $\mathrm{F1}$分数 $\mathrm{(\%)}$'
ly2_d = r'WADI $\mathrm{F1}$分数 $\mathrm{(\%)}$'

plot_dual_axis(
    dmlp_labels, F1_SWaT_d, F1_WADI_d,
    xlabel=lx_d, y1label=ly1_d, y2label=ly2_d,
    y1_lim=(0.80, 0.85), y1_ticks=[0.80, 0.81, 0.82, 0.83, 0.84, 0.85],
    y2_lim=(0.55, 0.60), y2_ticks=[0.55, 0.56, 0.57, 0.58, 0.59],
    filename='dmlp_dimension_analysis.pdf'
)

print("\nAll tasks completed successfully.")