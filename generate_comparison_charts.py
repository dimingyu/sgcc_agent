"""生成性能对比图表"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 性能数据
data = {
    'Method': ['Auto Agent', 'Champion Params'],
    'Accuracy': [0.8871, 0.8862],
    'F1 Score': [0.4526, 0.4324],
    'Recall': [0.3559, 0.3305],
    'Precision': [0.6213, 0.6250],
    'ROC-AUC': [0.8942, 0.8919]
}

df = pd.DataFrame(data)

# 创建图表
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Auto Agent vs Champion Parameters - Performance Comparison',
             fontsize=16, fontweight='bold')

metrics = ['Accuracy', 'F1 Score', 'Recall', 'Precision', 'ROC-AUC']
colors = ['#4CAF50', '#2196F3']  # 绿色 for Agent, 蓝色 for Champion

# 绘制条形图
for idx, metric in enumerate(metrics):
    row = idx // 3
    col = idx % 3
    ax = axes[row, col]

    values = df[metric].values
    x = np.arange(len(df))
    bars = ax.bar(x, values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

    # 添加数值标签
    for i, (bar, value) in enumerate(zip(bars, values)):
        height = bar.get_height()
        label = f'{value:.4f}'
        if metric == 'Accuracy':
            label += f'\n({value*100:.2f}%)'
        ax.text(bar.get_x() + bar.get_width()/2., height,
                label, ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_ylabel(metric, fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(df['Method'], fontsize=10)
    ax.set_ylim([0, max(values) * 1.2])
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    # 标记最优值
    best_idx = np.argmax(values)
    ax.patches[best_idx].set_edgecolor('gold')
    ax.patches[best_idx].set_linewidth(3)

# 删除多余的子图
axes[1, 2].axis('off')

# 在空白区域添加统计信息
ax_text = axes[1, 2]
summary_text = """
Performance Summary:
━━━━━━━━━━━━━━━━━━━━
Auto Agent wins: 4/5 metrics
━━━━━━━━━━━━━━━━━━━━

Key Improvements:
• Accuracy: +0.09%
• F1 Score: +4.7%
• Recall: +7.7%
• ROC-AUC: +0.26%

Agent Advantages:
✓ Zero configuration
✓ Fully automated
✓ Better overall performance
✓ No manual coding
"""

ax_text.text(0.1, 0.5, summary_text,
            transform=ax_text.transAxes,
            fontsize=11,
            verticalalignment='center',
            fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))

plt.tight_layout()
plt.savefig('output/performance_comparison.png', dpi=300, bbox_inches='tight')
print("✅ 性能对比图表已保存: output/performance_comparison.png")

# 创建雷达图
fig2, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))

# 数据准备（归一化到0-1范围以便可视化）
categories = ['Accuracy', 'F1 Score', 'Recall', 'Precision', 'ROC-AUC']
agent_values = [0.8871, 0.4526, 0.3559, 0.6213, 0.8942]
champion_values = [0.8862, 0.4324, 0.3305, 0.6250, 0.8919]

# 闭合雷达图
agent_values += agent_values[:1]
champion_values += champion_values[:1]

# 角度
angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
angles += angles[:1]

# 绘制
ax.plot(angles, agent_values, 'o-', linewidth=2, label='Auto Agent', color='#4CAF50')
ax.fill(angles, agent_values, alpha=0.25, color='#4CAF50')
ax.plot(angles, champion_values, 'o-', linewidth=2, label='Champion Params', color='#2196F3')
ax.fill(angles, champion_values, alpha=0.25, color='#2196F3')

# 设置标签
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=12)
ax.set_ylim(0, 1)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=10)
ax.grid(True, linestyle='--', alpha=0.7)

plt.title('Performance Metrics Radar Chart\nAuto Agent vs Champion Parameters',
         size=14, fontweight='bold', pad=20)
plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=12)

plt.tight_layout()
plt.savefig('output/performance_radar.png', dpi=300, bbox_inches='tight')
print("✅ 雷达图已保存: output/performance_radar.png")

# 创建详细对比表格图
fig3, ax = plt.subplots(figsize=(12, 4))
ax.axis('tight')
ax.axis('off')

# 表格数据
table_data = [
    ['Metric', 'Auto Agent', 'Champion Params', 'Difference', 'Winner'],
    ['Accuracy', '0.8871 (88.71%)', '0.8862 (88.62%)', '+0.09%', '🏆 Agent'],
    ['F1 Score', '0.4526', '0.4324', '+4.7%', '🏆 Agent'],
    ['Recall', '0.3559', '0.3305', '+7.7%', '🏆 Agent'],
    ['Precision', '0.6213', '0.6250', '-0.6%', '🏆 Champion'],
    ['ROC-AUC', '0.8942', '0.8919', '+0.26%', '🏆 Agent'],
]

table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                colWidths=[0.15, 0.25, 0.25, 0.15, 0.2])

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2.5)

# 设置表头样式
for i in range(5):
    cell = table[(0, i)]
    cell.set_facecolor('#4A90E2')
    cell.set_text_props(weight='bold', color='white')

# 设置行颜色
for i in range(1, 6):
    for j in range(5):
        cell = table[(i, j)]
        if i % 2 == 0:
            cell.set_facecolor('#F0F0F0')
        else:
            cell.set_facecolor('#FFFFFF')

        # 高亮获胜者
        if j == 4:
            if 'Agent' in table_data[i][j]:
                cell.set_facecolor('#C8E6C9')
                cell.set_text_props(weight='bold')
            elif 'Champion' in table_data[i][j]:
                cell.set_facecolor('#BBDEFB')
                cell.set_text_props(weight='bold')

plt.title('Detailed Performance Comparison', fontsize=14, fontweight='bold', pad=20)
plt.savefig('output/performance_table.png', dpi=300, bbox_inches='tight')
print("✅ 对比表格已保存: output/performance_table.png")

print("\n" + "="*60)
print("所有图表生成完成！")
print("="*60)
