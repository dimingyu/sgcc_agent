# 最大迭代次数配置说明

## 概述

最大迭代次数（`max_iterations`）控制了自动化数据挖掘Agent在性能不达标时的重试次数。当模型性能未达到设定阈值时，系统会根据LLM的建议自动调整超参数并重新训练，直到满足要求或达到最大迭代次数。

## 配置方式

系统支持3种配置方式，优先级从高到低：

### 1. 命令行参数（最高优先级）

```bash
python auto_agent.py "预测设备故障" --data-path data/equipment_failure --max-iterations 5
```

这种方式会覆盖配置文件和环境变量的设置。

### 2. 环境变量

在运行前设置环境变量：

```bash
export MAX_ITERATIONS=7
python auto_agent.py "预测设备故障" --data-path data/equipment_failure
```

或在 `.env` 文件中设置：

```
MAX_ITERATIONS=7
```

### 3. 配置文件默认值（最低优先级）

在 [src/utils/config.py](../src/utils/config.py#L55-L57) 中定义的默认值：

```python
'workflow': {
    'max_iterations': int(os.getenv('MAX_ITERATIONS', '10')),
}
```

当前默认值为 **10次迭代**。

## 工作原理

在每次迭代中，系统会：

1. **执行完整的数据挖掘流程**：数据加载 → 预处理 → 特征工程 → 模型训练 → 评估
2. **反馈分析**：比较实际指标与目标阈值
3. **LLM专家建议**：调用LLM分析性能问题并给出改进建议
4. **应用调整**：
   - 切换模型类型（lightgbm ↔ xgboost ↔ random_forest）
   - 调整超参数（n_estimators、learning_rate、max_depth等）
   - 处理类不平衡（设置class_weight或is_unbalance）
5. **重新执行**：使用调整后的配置重新训练

## 示例

### 场景1：快速验证（少量迭代）

```bash
# 只尝试3次，快速失败
python auto_agent.py "预测客户流失" --data-path data/churn --max-iterations 3
```

### 场景2：充分优化（更多迭代）

```bash
# 允许更多尝试以达到最佳性能
python auto_agent.py "预测设备故障" --data-path data/equipment_failure --max-iterations 15
```

### 场景3：使用环境变量

```bash
# 在CI/CD环境中统一配置
export MAX_ITERATIONS=5
python auto_agent.py "预测销量" --data-path data/sales
```

## 输出示例

运行时会显示当前迭代进度：

```
============================================================
自动化数据挖掘Agent
============================================================
任务: 预测设备故障
数据路径: data/equipment_failure
最大迭代次数: 10
============================================================

--- 第 1/10 次迭代 ---
[Stage 1] 数据加载
[Stage 2] Data Preprocessing
[Stage 3] Feature Engineering
[Stage 4] Model Training
[Stage 5] Model Evaluation
[Stage 6] Feedback Analysis

✗ 未达标的指标：
  - recall: 0.5000 (低于阈值 0.8，差距: 0.3000)
  - f1_score: 0.6667 (低于阈值 0.85，差距: 0.1833)

============================================================
LLM 专家建议：
============================================================
**1. Algorithm Selection:**
Switch from Random Forest to XGBoost or LightGBM...

**2. Hyperparameter Tuning:**
- Reduce learning_rate from 0.1 to 0.05-0.01
- Increase max_depth to 6-8 to improve recall
...
============================================================

应用参数调整进行下一次迭代

--- 第 2/10 次迭代 ---
...
```

## 相关代码

- **配置定义**: [src/utils/config.py](../src/utils/config.py#L55-L57)
- **DataAnalyzer使用**: [src/utils/data_analyzer.py](../src/utils/data_analyzer.py#L355-L358)
- **工作流执行**: [src/skills/data_mining_workflow_skill.py](../src/skills/data_mining_workflow_skill.py#L114-L183)
- **命令行参数**: [auto_agent.py](../auto_agent.py#L127-L132)

## 性能考虑

- **每次迭代时间**：通常1-5分钟（取决于数据大小和模型类型）
- **推荐设置**：
  - 开发/测试：3-5次迭代
  - 生产环境：10-15次迭代
  - 性能要求极高：15-20次迭代

## 注意事项

1. **迭代次数并非越多越好**：系统会检测是否陷入循环，如果连续3次尝试改进幅度<0.01，会建议停止
2. **资源消耗**：更多迭代意味着更多计算资源和时间
3. **LLM调用**：每次迭代都会调用LLM获取优化建议，注意API配额
4. **数据质量优先**：如果数据质量很差，增加迭代次数可能无法显著改善结果

## 疑难排查

### 问题：达到最大迭代次数但性能仍不达标

**可能原因**：
- 数据质量不足（缺失值过多、噪声大）
- 特征工程不充分
- 阈值设置过高
- 数据量太小

**解决方案**：
1. 检查并改善数据质量
2. 添加领域知识驱动的特征
3. 适当降低阈值要求
4. 收集更多数据

### 问题：每次迭代都没有改进

**可能原因**：
- LLM建议未生效
- 模型类型不适合当前问题
- 数据分布极端不平衡

**解决方案**：
1. 查看日志中的LLM建议
2. 手动指定model_type
3. 考虑采样或使用特定的不平衡学习方法
