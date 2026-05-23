import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 解决中文显示问题
# ==========================================
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# ==========================================
# 严格遵循论文公式与仿真逻辑的模型函数
# ==========================================
def vectorized_savings_calculation(X_ppd, Y_rate):
    """
    向量化计算 Kwak et al. (2024) 的比特率节省模型。
    使用预计算积分表或高效向量操作以支持高分辨率网格。
    """
    cutoff_time_ms = 333.0
    period_ms = 1000.0 / Y_rate
    
    # 确定每个数据点的有效积分上限 (limit_ms)
    limit_ms = np.minimum(period_ms, cutoff_time_ms)
    
    # 预计算 Target^2 的积分查找表 (Look-up Table)
    # Target(t) = 2 * sf(t) => Target^2 = 4 * sf(t)^2
    # 积分范围 0 到 333ms，分辨率 0.1ms
    t_highres = np.linspace(0, 333, 3331) 
    sf_t = 1.9469 * (t_highres ** 0.3475) + 9.5062
    target_sq = (2 * sf_t) ** 2
    
    # 累积求和模拟积分
    dt = 333.0 / 3330.0
    cum_integral = np.cumsum(target_sq) * dt
    # 修正数组长度匹配
    cum_integral = np.insert(cum_integral[:-1], 0, 0) # Shift to start from 0
    
    # 定义插值函数以获取任意时间的积分值
    def get_integral_val(limits):
        return np.interp(limits, t_highres, cum_integral)
    
    # 计算 Target(t) 与 Native PPD 的交点 t_cross
    # 仅当 t < t_cross 时，Savings > 0。
    # 解方程: 2 * (1.9469 * t^0.3475 + 9.5062) = Native
    val = (X_ppd / 2.0 - 9.5062) / 1.9469
    # 避免负数幂运算 (虽然在 30-100 PPD 范围内 val 恒 > 0)
    t_cross = np.power(np.maximum(val, 0), 1.0/0.3475)
    
    # 有效积分时间是 limit_ms 和 t_cross 的较小值
    t_eff = np.minimum(limit_ms, t_cross)
    
    # 获取有效时间内的 Target^2 积分值
    integral_target_sq_eff = get_integral_val(t_eff)
    
    # 计算面积: Area = Integral(1 - Target^2/Native^2) dt
    # Area = t_eff - (1/Native^2) * Integral(Target^2)
    area = t_eff - (1.0 / X_ppd**2) * integral_target_sq_eff
    
    # 平均节省率 = 总面积 / 总周期
    avg_savings = area / period_ms
    
    return avg_savings * 100.0

# ==========================================
# 生成高分辨率数据网格
# ==========================================
# 关键1：Y轴网格必须包含 3.0 Hz，以确保"折线"转折点锐利
ppds = np.linspace(30, 100, 400)
# 分两段生成 Rate，确保 3.0 被精确采样
rates_low = np.linspace(1, 3, 150, endpoint=True)
rates_high = np.linspace(3, 8, 250, endpoint=True)[1:] 
rates = np.concatenate([rates_low, rates_high])

X, Y = np.meshgrid(ppds, rates)
Z = vectorized_savings_calculation(X, Y)

# ==========================================
# 绘图
# ==========================================
fig, ax = plt.subplots(figsize=(7, 6))

# 关键2：Levels=256 彻底消除波纹 (Color banding)
contour_levels = np.linspace(0, 100, 256)
cp = ax.contourf(X, Y, Z, levels=contour_levels, cmap='viridis')

# 关键3：绘制等高线
line_levels = [10, 20, 30, 40, 50, 60, 70, 80]
cs = ax.contour(X, Y, Z, levels=line_levels, colors='white', linewidths=1.2)

# ==========================================
# 关键修改：计算等高线中点并设置标签位置
# ==========================================
label_positions = []
for collection in cs.collections:
    paths = collection.get_paths()
    if paths:
        # 获取当前等高线的所有路径，取最长的一条（防止断裂）
        path = max(paths, key=lambda p: len(p.vertices))
        verts = path.vertices
        # 取路径顶点数组的中间索引，作为标签位置
        mid_idx = len(verts) // 2
        label_positions.append(verts[mid_idx])

# 使用 manual 参数强制指定标签位置
ax.clabel(cs, inline=True, fmt='%d', fontsize=10, colors='white', manual=label_positions)

# ------------------------------------------
# 添加虚线网格与固定刻度
# ------------------------------------------
ax.set_xticks(np.arange(30, 101, 10))
ax.set_yticks(np.arange(1, 9, 1))
ax.grid(True, which='major', linestyle='--', linewidth=0.7, color='gray', alpha=0.5)

# 坐标轴与标签 (中文翻译)
ax.set_xlabel('显示设备原生分辨率 (ppd)', fontsize=12)
ax.set_ylabel('扫视频率 (Hz)', fontsize=12)

# Colorbar (中文翻译)
cbar = fig.colorbar(cp, ticks=np.arange(0, 101, 10))
cbar.set_label('ECSR (%)', fontsize=12)

# Y轴反转 (1Hz 在上，8Hz 在下)
ax.invert_yaxis()

plt.tight_layout()
plt.savefig('./heatmap_centered_labels_cn.png', dpi=300)
plt.show()