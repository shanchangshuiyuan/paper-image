import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import matplotlib.font_manager as fm

# ==========================================
# 1. 字体配置
# ==========================================
zh_font_name = "SimSun"        # 宋体
en_font_name = "Times New Roman" # 罗马体

LABEL_SIZE = 32  
TICK_SIZE = 24   
LEGEND_SIZE = 24 

zh_font = {'family': zh_font_name, 'size': LABEL_SIZE}

# 全局基础配置
rcParams['font.family'] = 'serif'
rcParams['font.serif'] = [en_font_name]
rcParams['axes.unicode_minus'] = False
rcParams['mathtext.fontset'] = 'stix' # 关键：使数学公式字体接近 Times

rcParams['xtick.labelsize'] = TICK_SIZE
rcParams['ytick.labelsize'] = TICK_SIZE

# 定义统一的标签字符串
# \mathrm{} 确保英文为正体罗马字，\ 为 LaTeX 中的空格
label_x = '扫视后时间 $\mathrm{t \ (ms)}$'
label_y = '空间频率阈值 $\mathrm{SF(t) \ (cpd)}$'

# ==========================================
# 2. 模型与参数
# ==========================================
def recovery_model(t, k1, k2, k3):
    return k1 * (np.power(t, k2)) + k3

p_base = [1.9469, 0.3475, 9.5062]
t_smooth = np.linspace(0, 500, 100)

# ==========================================
# 3. 数据模拟
# ==========================================
np.random.seed(42)
n_trials = 600
t_data = np.random.uniform(5, 495, n_trials)
thresholds = recovery_model(t_data, *p_base)
sf_data = thresholds + np.random.normal(0, 3.5, n_trials)
sf_data = np.clip(sf_data, 8, 27)

correct_t, correct_sf = [], []
incorrect_t, incorrect_sf = [], []

for t, sf, th in zip(t_data, sf_data, thresholds):
    distance = sf - th
    prob_success = 0.5 + 0.5 / (1 + np.exp(0.8 * distance))
    if np.random.rand() < prob_success:
        correct_t.append(t)
        correct_sf.append(sf)
    else:
        incorrect_t.append(t)
        incorrect_sf.append(sf)

# -------------------------------------------------------
# 输出图 (a): 单人实验数据
# -------------------------------------------------------
fig1, ax1 = plt.subplots(figsize=(10, 8.5))

x_grid = np.linspace(0, 500, 200)
y_grid = np.linspace(8, 27, 200)
X, Y = np.meshgrid(x_grid, y_grid)
Th_grid = recovery_model(X, *p_base)
Dist_grid = Y - Th_grid
Prob_grid = 0.5 + 0.5 / (1 + np.exp(0.8 * Dist_grid))

colors = [(0.2, 0.0, 0.4), (0.0, 0.0, 1.0), (0.0, 0.8, 0.4), (1.0, 1.0, 0.0)]
cmap_custom = LinearSegmentedColormap.from_list('psych_map', colors)

ax1.imshow(Prob_grid, extent=[0, 500, 8, 27], origin='lower', 
           aspect='auto', cmap=cmap_custom, alpha=0.9)

ax1.scatter(correct_t, correct_sf, c='blue', s=40, alpha=0.8, edgecolors='white', linewidth=0.5)
ax1.scatter(incorrect_t, incorrect_sf, c='red', s=40, alpha=0.8, edgecolors='white', linewidth=0.5)

y_threshold = recovery_model(t_smooth, *p_base)
ax1.plot(t_smooth, y_threshold, color='white', linewidth=4)

# --- 修改后的标签 ---
ax1.set_xlabel(label_x, fontdict=zh_font)
ax1.set_ylabel(label_y, fontdict=zh_font)

legend_elements_a = [
    Line2D([0], [0], color='white', lw=4, label='拟合曲线'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=12, label='正确试次'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=12, label='错误试次')
]
leg1 = ax1.legend(handles=legend_elements_a, loc='lower right', frameon=True)
for text in leg1.get_texts():
    text.set_fontproperties(fm.FontProperties(family=zh_font_name, size=LEGEND_SIZE))

ax1.grid(True, linestyle='-', alpha=0.3, color='gray')
plt.tight_layout()
plt.savefig('saccade_recovery_a.pdf', format='pdf', dpi=300)

# -------------------------------------------------------
# 输出图 (b): 群体数据
# -------------------------------------------------------
fig2, ax2 = plt.subplots(figsize=(10, 8.5))

n_subjects = 12
line_styles = ['--', '-.', ':', '--', '-.'] 
colors_list = ['#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231', 
               '#911eb4', '#46f0f0', '#f032e6', '#bcf60c', '#fabebe', 
               '#008080', '#e6beff']

for i in range(n_subjects):
    k1_r = p_base[0] + np.random.normal(0, 0.5)
    k2_r = p_base[1] + np.random.normal(0, 0.08)
    k3_r = p_base[2] + np.random.normal(0, 3.0)
    curve = recovery_model(t_smooth, k1_r, k2_r, k3_r)
    ls = line_styles[i % len(line_styles)]
    c = colors_list[i % len(colors_list)]
    ax2.plot(t_smooth, curve, linestyle=ls, color=c, linewidth=2.5, alpha=0.9)

model_curve = recovery_model(t_smooth, *p_base)
ax2.plot(t_smooth, model_curve, color='gray', linewidth=7, alpha=0.8)

# --- 修改后的标签 ---
ax2.set_xlabel(label_x, fontdict=zh_font)
ax2.set_ylabel(label_y, fontdict=zh_font)
ax2.set_xlim(0, 500)
ax2.set_ylim(8, 30)

leg2 = ax2.legend([Line2D([0], [0], color='gray', lw=7)], ['模型拟合曲线'], loc='lower right', frameon=False)
for text in leg2.get_texts():
    text.set_fontproperties(fm.FontProperties(family=zh_font_name, size=LEGEND_SIZE))

ax2.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig('saccade_recovery_b.pdf', format='pdf', dpi=300)

plt.show()