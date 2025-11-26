# GenericDataMiningAgent - 智能数据挖掘Agent

一个基于 Semantic Kernel 理念的 LLM Agent，能够**自动化**地执行各类数据挖掘任务。

## ✨ 核心特性

### 🤖 智能配置生成 (NEW!)

使用本地LLM (Ollama + Qwen3-Coder-30B) **自动分析数据**并**生成配置**:
- 只需输入任务描述和数据路径
- 自动生成 `data_info` 和 `preferences` 配置
- 零配置,开箱即用

### 🎯 模块化技能系统

- **DataLoaderSkill**: 数据加载和表连接
- **DataPreprocessingSkill**: 缺失值处理、异常值处理、特征编码
- **FeatureEngineeringSkill**: 特征生成和特征选择
- **ModelTrainingSkill**: 多种机器学习模型训练
- **PredictionSkill**: 预测生成和结果输出
- **FeedbackAnalysisSkill**: 性能分析和策略调整建议
- **DataMiningWorkflowSkill**: 核心工作流编排

### 💡 智能决策能力

- 自动评估模型性能
- 基于反馈调整工作流参数
- 支持多次迭代优化
- 智能错误恢复

## 🚀 快速开始

### 方式1: 智能Agent (推荐) 🔥

**只需一句话描述任务!**

#### 交互式使用
```bash
python smart_agent.py
```
按提示输入任务描述和数据路径即可。

#### 命令行使用
```bash
python auto_agent.py "预测下月电费逾期用户" --data-path ./data/feerisk
```

#### 测试环境
```bash
python test_analyzer.py
```

### 方式2: 手动配置 (高级用户)

```python
from agent.data_mining_agent import DataMiningAgent
from utils.config import Config

# 初始化
config = Config()
agent = DataMiningAgent(config=config)

# 手动定义配置
data_info = {
    'data_path': './data/feerisk',
    'table_specs': [...],  # 详细配置
    'target_column': 'is_overdue'
}

preferences = {
    'model_type': 'lightgbm',
    'thresholds': {'f1_score': 0.85}
}

# 执行任务
result = agent.execute_task(
    task_description="预测下月电费逾期用户",
    data_info=data_info,
    preferences=preferences
)
```

查看完整示例: [example.py](example.py)

## 📦 安装

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 配置环境变量
```bash
cp .env.example .env
```

编辑 `.env`:
```env
# Ollama Configuration
OLLAMA_HOST=http://114.212.84.40:57562
OLLAMA_MODEL=qwen3-coder:30b

# Project Configuration
DATA_PATH=./data
OUTPUT_PATH=./output
F1_THRESHOLD=0.85
```

### 3. 准备数据
将CSV文件放入 `data/` 目录。项目包含示例数据 `data/feerisk/`:
- `user_info.csv` - 用户基本信息
- `payment_history.csv` - 支付历史
- `labels.csv` - 标签数据

## 📖 使用指南

### 智能Agent使用

#### 基础示例
```bash
# 使用默认数据
python auto_agent.py "预测下月电费逾期用户"

# 指定数据路径
python auto_agent.py "预测客户流失" --data-path ./data/churn

# 安静模式(适合脚本调用)
python auto_agent.py "信用评分" --data-path ./data/credit --quiet
```

#### Python代码中使用
```python
import asyncio
from utils.config import Config
from utils.data_analyzer import DataAnalyzer

async def main():
    # 初始化配置和分析器
    config = Config()
    analyzer = DataAnalyzer(config=config)

    # 自动生成配置
    data_info, preferences = await analyzer.auto_generate_config(
        data_path="./data/feerisk",
        task_description="预测下月电费逾期用户"
    )

    # 执行任务
    from agent.data_mining_agent import DataMiningAgent
    agent = DataMiningAgent()
    result = agent.execute_task(
        task_description="预测下月电费逾期用户",
        data_info=data_info,
        preferences=preferences
    )

    return result

asyncio.run(main())
```

### 工作原理

```
用户输入任务描述
    ↓
LLM分析数据文件结构
    ↓
自动生成 data_info (表配置、JOIN规则、目标列)
    ↓
自动生成 preferences (模型参数、特征工程)
    ↓
执行数据挖掘工作流
    ↓
输出预测结果和报告
```

### 对比: 智能方式 vs 传统方式

| 功能 | 传统方式 | 智能方式 |
|------|---------|---------|
| 配置代码 | 115+ 行 | 0 行 |
| 配置时间 | 30+ 分钟 | 1 分钟 |
| 学习成本 | 需要理解所有参数 | 只需描述任务 |
| 数据分析 | 手动分析 | 自动分析 |
| 易用性 | 需要编程经验 | 自然语言交互 |

## 🎯 应用场景

### 金融风控
```bash
python auto_agent.py "预测信用卡逾期风险" --data-path data/credit_card
python auto_agent.py "检测欺诈交易" --data-path data/fraud
```

### 电商营销
```bash
python auto_agent.py "预测用户购买意向" --data-path data/purchase
python auto_agent.py "识别高价值客户" --data-path data/customers
```

### 运营优化
```bash
python auto_agent.py "预测设备故障" --data-path data/equipment
python auto_agent.py "优化库存管理" --data-path data/inventory
```

## 🔧 支持的功能

### 机器学习模型
- LightGBM (推荐)
- XGBoost
- Random Forest
- Logistic Regression
- Gradient Boosting
- SVM

### 特征工程
- **日期特征**: 年、月、日、星期
- **聚合特征**: 按组统计(均值、总和、计数)
- **算术特征**: 加减乘除运算
- **分箱特征**: 连续值离散化
- **交叉特征**: 特征交互
- **比率特征**: 特征比值

### 特征选择
- K-Best 选择
- 方差过滤
- 相关性过滤
- 递归特征消除 (RFE)
- 基于特征重要性选择

## 📊 项目结构

```
sgcc_agent/
├── src/
│   ├── agent/                  # Agent 核心
│   │   └── data_mining_agent.py
│   ├── planner/                # 工作流规划器
│   │   └── data_mining_planner.py
│   ├── skills/                 # 技能模块
│   │   ├── data_loader_skill.py
│   │   ├── data_preprocessing_skill.py
│   │   ├── feature_engineering_skill.py
│   │   ├── model_training_skill.py
│   │   ├── prediction_skill.py
│   │   ├── feedback_analysis_skill.py
│   │   └── data_mining_workflow_skill.py
│   ├── memory/                 # 记忆系统
│   │   └── short_term_memory.py
│   └── utils/                  # 工具函数
│       ├── config.py           # 配置管理
│       ├── logger.py           # 日志工具
│       └── data_analyzer.py    # 智能数据分析器 (NEW!)
├── data/                       # 数据目录
│   └── feerisk/               # 示例数据
├── config/                     # 配置文件
├── output/                     # 输出目录
├── logs/                       # 日志目录
├── smart_agent.py             # 智能Agent交互式入口 (NEW!)
├── auto_agent.py              # 智能Agent命令行入口 (NEW!)
├── test_analyzer.py           # 测试脚本 (NEW!)
├── example.py                 # 手动配置示例
├── requirements.txt           # 依赖列表
├── README.md                  # 本文件
├── QUICKSTART.md              # 快速入门指南
├── ARCHITECTURE.md            # 架构设计文档
└── CHANGELOG.md               # 更新日志
```

## 📚 文档

- [QUICKSTART.md](QUICKSTART.md) - 快速入门指南
- [ARCHITECTURE.md](ARCHITECTURE.md) - 架构设计文档
- [CHANGELOG.md](CHANGELOG.md) - 版本更新日志

## 🔍 故障排查

### LLM连接问题
```bash
# 测试Ollama服务
curl http://114.212.84.40:57562/api/tags

# 修改配置
export OLLAMA_HOST=http://your-host:port
export OLLAMA_MODEL=your-model
```

### 数据格式问题
```bash
# 验证数据可读性
python -c "
import pandas as pd
df = pd.read_csv('data/feerisk/user_info.csv')
print(df.info())
print(df.head())
"
```

### 查看详细日志
```bash
export LOG_LEVEL=DEBUG
python auto_agent.py "任务描述"
```

```

## 📅 更新日志

查看 [CHANGELOG.md](CHANGELOG.md) 获取完整的版本历史。

---

**立即开始使用:**

```bash
# 测试环境
python test_analyzer.py

# 运行智能Agent
python smart_agent.py
```

或查看 [快速开始指南](QUICKSTART.md)
