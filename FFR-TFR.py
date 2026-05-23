import numpy as np
import matplotlib.pyplot as plt
from skimage import data, transform, filters, img_as_float
import matplotlib.patches as mpatches
from skimage import io
from skimage import img_as_float

# --- 0. 设置中文字体 (关键步骤) ---
config = {
    "font.family": "sans-serif",
    "font.sans-serif": [
        "SimSun",           # 宋体
        "SimHei",           # 黑体
        "Microsoft YaHei",  # 微软雅黑
        "Arial Unicode MS", # Mac
        "PingFang SC",      # Mac
        "Heiti TC",         # Mac
        "sans-serif"
    ],
    "axes.unicode_minus": False,
    "mathtext.fontset": 'stix',
    "font.size": 22
}
plt.rcParams.update(config)

# --- 1. 准备素材与辅助函数 ---
base_img = img_as_float(io.imread('./a.png'))
base_img = transform.resize(base_img, (600, 800))
H, W, C = base_img.shape

# 定义注视点
start_pos = (int(H * 0.5), int(W * 0.5))
gaze_pos = (int(H * 0.35), int(W * 0.85))

# --- 关键修改：生成非常模糊的背景图 ---
# Sigma=10 产生非常强烈的模糊效果
img_outer_blurred = filters.gaussian(base_img, sigma=5, channel_axis=-1)

# 生成基底图像
img_1x1 = base_img.copy()

# 注视点渲染合成
def compose_foveated(inner_img, outer_img, focus_point, radius_ratio=0.2):
    fy, fx = focus_point
    y, x = np.ogrid[:H, :W]
    mask = (x - fx)**2 + (y - fy)**2 < (min(H, W) * radius_ratio)**2
    result = outer_img.copy()
    result[mask] = inner_img[mask]
    return result, mask

# 模糊函数
def apply_blur(img, sigma):
    if sigma <= 0: return img.copy()
    return filters.gaussian(img, sigma=sigma, channel_axis=-1)

# --- 2. 生成渲染结果 ---
# (a) NFR: 全图清晰
img_native = img_1x1

# (b) FFR: 背景极度模糊，注视点固定在起始点
img_ffr, _ = compose_foveated(img_1x1, img_outer_blurred, start_pos)

# (c) TFR: 背景极度模糊，注视点在目标点
img_tfr_saccade, _ = compose_foveated(img_1x1, img_outer_blurred, gaze_pos)

# Ours 序列 (背景均为极度模糊)

# (d) ours (扫视抑制期): Sigma=3
blur_100ms = apply_blur(img_1x1, sigma=3)
img_ours_100ms, _ = compose_foveated(blur_100ms, img_outer_blurred, gaze_pos)

# (e) ours (恢复期100ms): Sigma=2
blur_saccade = apply_blur(img_1x1, sigma=2) 
img_ours_saccade, _ = compose_foveated(blur_saccade, img_outer_blurred, gaze_pos)

# (f) ours (恢复期300ms): Sigma=1
blur_300ms = apply_blur(img_1x1, sigma=1)
img_ours_300ms, _ = compose_foveated(blur_300ms, img_outer_blurred, gaze_pos)

# (g) ours (恢复期500ms): Sigma=0 (全清)
img_ours_500ms, _ = compose_foveated(img_1x1, img_outer_blurred, gaze_pos)

# (h) ours (稳定注视期): Sigma=0 (全清)
img_ours_stable, _ = compose_foveated(img_1x1, img_outer_blurred, gaze_pos)

# --- 3. 可视化绘图 ---
fig, axes = plt.subplots(2, 4, figsize=(20, 12)) 

configs = [
    # Row 1
    {"img": img_native,         "title": "",       "phase": ""},
    {"img": img_ffr,            "title": "",       "phase": ""},
    {"img": img_tfr_saccade,    "title": "",         "phase": ""},
    {"img": img_ours_100ms,     "title": "",    "phase": "", "mark_fovea": True},

    # Row 2
    {"img": img_ours_saccade,   "title": "",    "phase": "", "mark_fovea": True},
    {"img": img_ours_300ms,     "title": "",    "phase": "", "mark_fovea": True},
    {"img": img_ours_500ms,     "title": "",    "phase": "", "mark_fovea": True},
    {"img": img_ours_stable,    "title": "",      "phase": "", "mark_fovea": True}
]

ax_flat = axes.flatten()

for i, cfg in enumerate(configs):
    ax = ax_flat[i]
    
    ax.imshow(cfg["img"])
    
    full_title = f"{cfg['title']}\n[{cfg['phase']}]" if cfg['phase'] else cfg['title']
    ax.set_xlabel(full_title, fontsize=20, fontweight='bold')
    
    ax.set_xticks([]) 
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    
    # --- 视觉标注 ---
    
    # 1. 标记起始点
    ax.scatter([start_pos[1]], [start_pos[0]], c='white', marker='o', s=60, alpha=0.9, edgecolors='black', linewidth=1)
    if i == 0:
        ax.text(start_pos[1], start_pos[0]+100, "起始点", color='white', ha='center', fontsize=22)

    # 2. 标记目标点
    ax.scatter([gaze_pos[1]], [gaze_pos[0]], c='lime', marker='+', s=150, linewidth=3)
    if i == 0:
        ax.text(gaze_pos[1], gaze_pos[0]-40, "目标点", color='lime', ha='center', fontsize=22, fontweight='bold')

    # 3. FFR 标注
    if i == 1:
        circle_ffr = mpatches.Circle((start_pos[1], start_pos[0]), radius=60, fill=False, edgecolor='yellow', linewidth=2, linestyle='-')
        ax.add_patch(circle_ffr)
        ax.text(start_pos[1], start_pos[0]+150, "中央凹区域", color='yellow', ha='center', fontsize=22, fontweight='bold')

    # 4. Ours 动态区域标注
    if cfg.get("mark_fovea"):
        circle = mpatches.Circle((gaze_pos[1], gaze_pos[0]), radius=60, fill=False, edgecolor='cyan', linewidth=2, linestyle='--')
        ax.add_patch(circle)

plt.savefig('blur_comparison_final.png', dpi=600, bbox_inches='tight')
plt.show()