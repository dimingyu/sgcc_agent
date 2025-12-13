# 智能数据挖掘Agent

基于LLM的自动化数据挖掘系统，能够根据自然语言描述自动分析数据、生成配置并执行机器学习任务。

## 快速开始

### 1. 运行自动Agent（推荐）

使用LLM自动分析数据并生成配置：

```bash
python auto_agent.py --task "逾期风险预测" --data-path "data/split_tables_complex"
```

### 2. 运行冠军方法

两种方式运行冠军方案：

**方式A：使用Agent框架**
```bash
python run_champion_params.py
```

**方式B：直接训练（不使用Agent）**
```bash
python train_champion_direct.py
```

## 核心特性

### 🤖 智能配置生成

- **零配置**：只需输入任务描述和数据路径
- **自动分析**：LLM自动分析数据结构和关系
- **反思机制**：自动检测并修正配置错误（最多3次重试）
- **配置验证**：自动验证表连接、列名等配置正确性

### 🎯 模块化技能系统

6大核心技能模块：

1. **DataLoaderSkill** - 数据加载和多表连接
2. **DataPreprocessingSkill** - 数据预处理和编码
3. **FeatureEngineeringSkill** - 特征工程和选择
4. **ModelTrainingSkill** - 模型训练和评估
5. **PredictionSkill** - 预测生成和输出
6. **FeedbackAnalysisSkill** - 性能分析和优化建议

### 💡 智能优化

- **自动迭代**：基于性能指标自动调整参数
- **批量训练**：每次迭代训练多个模型，选择最优
- **LLM分析**：智能分析失败原因并提供优化建议
- **最大迭代次数可配置**：通过命令行、配置文件或环境变量设置

## 架构设计

```
┌─────────────────────────────────────────────┐
│         DataMiningAgent (主代理)             │
│  - 接收任务描述                              │
│  - 协调各组件                                │
│  - 维护执行上下文                            │
└──────────────┬──────────────────────────────┘
               │
               ▼
    ┌──────────────────┐
    │  Planner (规划器) │
    │  - 生成工作流配置 │
    └──────────┬───────┘
               │
               ▼
    ┌────────────────────────────┐
    │  DataMiningWorkflowSkill   │
    │  - 执行完整工作流          │
    │  - 批量模型训练            │
    │  - 反馈循环优化            │
    └────────────┬───────────────┘
                 │
                 ▼
    ┌──────────────────────────────┐
    │    6大核心技能模块           │
    │  - DataLoader                │
    │  - Preprocessing             │
    │  - FeatureEngineering        │
    │  - ModelTraining             │
    │  - Prediction                │
    │  - FeedbackAnalysis          │
    └──────────────────────────────┘
```

## 执行流程

```
数据加载 → 数据预处理 → 特征工程 → 批量模型训练
    ↓                                    ↓
 多表连接                           评估选最优
    ↓                                    ↓
特征编码                         性能达标？
                                      ↓
                                  是 → 生成预测
                                      ↓
                                  否 → LLM分析
                                      ↓
                                  调整参数重试
                                 (最多N次迭代)
```

## 配置系统

### 智能配置生成

系统使用本地LLM (Ollama + Qwen3-Coder-30B) 自动生成两部分配置：

1. **data_info** - 数据结构配置
   - 表定义和文件路径
   - 多表连接规则
   - 目标列定义

2. **preferences** - 训练偏好配置
   - 模型类型和参数
   - 编码策略（Label/Ordinal/OneHot/Word2Vec）
   - 特征工程配置
   - 性能阈值

### 反思机制

配置生成支持自动错误检测和修正：

```
生成配置 → 验证配置 → 发现错误？
                         ↓
                      是 → 反馈给LLM
                         ↓
                      修正配置
                         ↓
                      重新验证
                    (最多3次重试)
```

**验证规则**：
- 表名和列名必须存在
- Join配置必须正确
- 目标列必须在某个表中
- 特征工程引用的列必须可用
- 不允许使用ID列作为group_by

### 最大迭代次数配置

支持3种配置方式（优先级从高到低）：

1. **命令行参数**：
```bash
python auto_agent.py --task "预测" --max-iterations 5
```

2. **环境变量**：
```bash
export MAX_ITERATIONS=5
```

3. **配置文件** `.env`：
```
MAX_ITERATIONS=5
```

默认值：3次迭代

## 冠军方案

系统包含验证过的冠军方案配置：

**模型**: LightGBM

**关键参数**:
- `learning_rate: 0.005` - 小学习率
- `n_estimators: 2000` - 大量树
- `num_leaves: 31` - 树复杂度
- `reg_alpha: 0.25, reg_lambda: 0.25` - 正则化

**编码策略**:
- `education, month, day_of_week`: Ordinal encoding (保留顺序)
- `job, marital, contact`: Label encoding
- `default, housing, loan, poutcome`: Ordinal encoding

**运行方式**:
```bash
# 使用Agent框架
python run_champion_params.py

# 或直接训练
python train_champion_direct.py
```

## 技术栈

- **Agent框架**: Semantic Kernel理念
- **LLM**: Ollama + Qwen3-Coder-30B
- **机器学习**: LightGBM, XGBoost, RandomForest
- **数据处理**: Pandas, Scikit-learn
- **特征编码**: Word2Vec支持

## 项目结构

```
sgcc_agent/
├── auto_agent.py              # 自动Agent主程序
├── run_champion_params.py     # 冠军方案（Agent框架）
├── train_champion_direct.py   # 冠军方案（直接训练）
├── src/
│   ├── agent/
│   │   └── data_mining_agent.py      # 主Agent
│   ├── planner/
│   │   └── data_mining_planner.py    # 工作流规划器
│   ├── skills/
│   │   ├── data_loader_skill.py      # 数据加载
│   │   ├── data_preprocessing_skill.py    # 数据预处理
│   │   ├── feature_engineering_skill.py   # 特征工程
│   │   ├── model_training_skill.py        # 模型训练
│   │   ├── prediction_skill.py            # 预测生成
│   │   ├── feedback_analysis_skill.py     # 反馈分析
│   │   └── data_mining_workflow_skill.py  # 工作流编排
│   ├── memory/
│   │   └── short_term_memory.py      # 短期记忆
│   └── utils/
│       ├── config.py              # 配置管理
│       ├── logger.py              # 日志系统
│       ├── llm_client.py          # LLM客户端
│       └── data_analyzer.py       # 智能数据分析器
├── data/                      # 数据目录
├── output/                    # 输出目录
└── docs/                      # 文档目录
```

## 输出文件

运行完成后会生成：

- `output/predictions.csv` - 预测结果（自动Agent）
- `output/predictions_champion.csv` - 预测结果（冠军方案Agent）
- `output/predictions_champion_direct.csv` - 预测结果（冠军方案直接）
- `output/model.pkl` - 训练好的模型
- `logs/auto_agent_*.log` - 执行日志

## 依赖安装

```bash
pip install -r requirements.txt
```

主要依赖：
- semantic-kernel
- pandas
- scikit-learn
- lightgbm
- xgboost

## 最佳实践

### 数据准备
- 确保CSV文件编码一致（推荐UTF-8）
- 表之间通过ID列关联
- 目标列必须在某个表中

### 任务描述
- 清晰描述预测目标
- 例如："预测客户是否会逾期"、"预测用户流失风险"

### 性能优化
- 使用LightGBM处理大规模数据
- 调整max_iterations控制训练时间
- 批量训练提高模型选择质量

## 许可证

MIT License
