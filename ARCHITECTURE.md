# GenericDataMiningAgent 架构说明

## 项目概述

GenericDataMiningAgent 是一个基于 Semantic Kernel 理念设计的智能数据挖掘代理系统。它通过模块化的技能(Skills)系统和智能的工作流编排，实现了从数据加载到预测输出的全自动化数据挖掘流程。

## 架构设计

### 1. 核心组件

```
┌─────────────────────────────────────────────────────────────┐
│                    DataMiningAgent (主代理)                   │
│  - 接收任务描述                                               │
│  - 协调各组件                                                 │
│  - 维护执行上下文                                             │
│  - 支持固定流程与开放世界两种模式                               │
└──────────────┬─────────────────────────────────┬────────────┘
               │                                 │
               ▼                                 ▼
    ┌──────────────────┐              ┌──────────────────┐
    │  Planner (规划器) │              │  Memory (记忆)    │
    │  ━━ 固定流程 ━━   │              │  - 短期记忆       │
    │  - 加载预定义配置 │              │  - 上下文管理     │
    │  ┄┄ 开放流程 ┄┄   │              │  - 决策历史       │
    │  - LLM动态生成    │              │  - 任务状态追踪   │
    │  - 实时优化调整   │              └──────────────────┘
    └──────────────────┘
               │
               ├─────────────────────────────────────────────┐
               │                                             │
               ▼ (固定流程 - 实线)                            ▼ (开放流程 - 虚线)
    ┌──────────────────────────────┐              ┌┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┐
    │  DataMiningWorkflowSkill     │              ┆  LLM Orchestrator      ┆
    │  - 固定步骤编排               │              ┆  - 动态任务分解         ┆
    │  - 协调预定义 Skills          │              ┆  - 实时策略调整         ┆
    │  - 执行反馈循环               │              ┆  - 自主调用 Skills      ┆
    │  - 处理异常和重试             │              ┆  - 推理与决策          ┆
    └──────────────────────────────┘              └┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┘
               │                                             │
               │                                             ┆
               ▼                                             ┆
    ┌──────────────────────────────────────────────────┐    ┆
    │              Atomic Skills (原子技能层)            │◄───┘
    ├──────────────────────────────────────────────────┤
    │  DataLoaderSkill        数据加载和表连接          │
    │  DataPreprocessingSkill 数据预处理               │
    │  FeatureEngineeringSkill 特征工程                │
    │  ModelTrainingSkill     模型训练                 │
    │  PredictionSkill        预测生成                 │
    │  FeedbackAnalysisSkill  反馈分析                 │
    │  + 任意自定义 Skills     (可扩展)                 │
    └──────────────────────────────────────────────────┘

    图例：
    ━━━  实线：固定工作流（数据挖掘标准流程）
    ┄┄┄  虚线：开放世界流程（LLM 自主生成）
```

### 2. 执行流程

系统支持两种执行模式：

#### 2.1 固定流程模式 (━━━ 实线)

**适用场景**: 数据挖掘、标准机器学习任务

```
用户请求
   │
   ▼
┌──────────────────┐
│ 任务理解与配置生成  │  (Planner - 加载预定义配置)
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│   数据加载        │  (DataLoaderSkill)
│ - 加载多表数据     │
│ - 表连接          │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│   数据预处理      │  (DataPreprocessingSkill)
│ - 缺失值处理      │
│ - 异常值处理      │
│ - 特征编码        │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│   特征工程        │  (FeatureEngineeringSkill)
│ - 特征生成        │
│ - 特征选择        │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│   模型训练        │  (ModelTrainingSkill)
│ - 训练模型        │
│ - 交叉验证        │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│   模型评估        │
│ - 计算指标        │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│   反馈分析        │  (FeedbackAnalysisSkill)
│ - 分析指标        │
│ - 生成建议        │
└────────┬─────────┘
         │
         ├─→ 指标达标? ─── 是 ───┐
         │                      │
         否                     ▼
         │              ┌──────────────┐
         │              │  预测生成     │
         │              │ - 生成预测    │
         │              │ - 保存结果    │
         │              └──────┬───────┘
         │                     │
         └─→ 调整参数/回溯      │
            (最多N次迭代)        │
                               ▼
                           完成/返回结果
```

#### 2.2 开放世界流程模式 (┄┄┄ 虚线)

**适用场景**: 复杂任务、创意性任务、未知领域探索

```
用户请求
   │
   ▼
┌┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┐
┆ LLM 任务理解    ┆  (Planner - 动态推理)
┆ - 分析用户意图  ┆
┆ - 识别子任务    ┆
└┄┄┄┄┄┄┬┄┄┄┄┄┄┄┄┄┘
       ┆
       ▼
┌┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┐
┆ 动态生成工作流   ┆  (LLM Orchestrator)
┆ - 分解任务步骤   ┆
┆ - 选择 Skills    ┆
┆ - 定义执行顺序   ┆
└┄┄┄┄┄┄┬┄┄┄┄┄┄┄┄┄┘
       ┆
       ┆ ┌──────────────────────┐
       ┆ │ 可用原子技能池         │
       ┆ │ - DataLoaderSkill    │
       └┄┤ - FeatureEngineering │
         │ - ModelTraining      │
       ┌┄┤ - CustomSkills       │
       ┆ │ - ...                │
       ┆ └──────────────────────┘
       ▼
┌┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┐
┆ 执行步骤 N       ┆  (动态调用 Skills)
┆ - LLM 推理决策   ┆
┆ - 调用原子技能   ┆
┆ - 观察结果       ┆
└┄┄┄┄┄┄┬┄┄┄┄┄┄┄┄┄┘
       ┆
       ▼
┌┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┐
┆ 结果评估与推理   ┆  (FeedbackAnalysisSkill + LLM)
┆ - 分析当前状态   ┆
┆ - 判断是否完成   ┆
└┄┄┄┄┄┄┬┄┄┄┄┄┄┄┄┄┘
       ┆
       ├┄→ 任务完成? ─── 是 ───┐
       ┆                      │
       否                     ▼
       ┆              ┌┄┄┄┄┄┄┄┄┄┄┄┄┄┐
       ┆              ┆  输出结果     ┆
       ┆              ┆ - 格式化输出  ┆
       ┆              ┆ - 生成报告    ┆
       ┆              └┄┄┄┄┬┄┄┄┄┄┄┄┘
       ┆                   │
       └┄→ 调整策略/继续    │
          (LLM 自主决策)    │
                           ▼
                       完成/返回结果
```

#### 2.3 混合模式

在实际应用中，两种模式可以结合使用：

```
用户请求
   │
   ▼
┌┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┐
┆ LLM 分析任务类型 ┆
└┄┄┄┄┄┄┬┄┄┄┄┄┄┄┄┄┘
       ┆
       ┆
       ├─────────────┬─────────────┐
       ┆             │             ┆
       ▼             ▼             ▼
   标准任务     半结构化任务   创新任务
   (固定流程)    (混合模式)   (开放流程)
       │             │             ┆
       │          ━━╋┄┄           ┆
       │         固定+动态          ┆
       │             │             ┆
       └─────────────┴─────────────┘
                     │
                     ▼
                 返回结果
```

### 3. 技能系统详解

#### DataLoaderSkill (数据加载技能)

**功能**:
- 加载多种格式文件 (CSV, Excel, Parquet, JSON)
- 支持自定义编码和分隔符
- 多表连接 (Left, Right, Inner, Outer)
- 数据质量检查

**接口**:
```python
load_data(data_path, table_specs) -> Dict[str, DataFrame]
join_tables(dfs, join_specs) -> DataFrame
get_table_info(df) -> Dict[str, Any]
```

#### DataPreprocessingSkill (数据预处理技能)

**功能**:
- 缺失值处理 (均值/中位数/众数/删除/前向填充/后向填充)
- 异常值处理 (IQR/Z-score/裁剪/删除)
- 特征编码 (标签编码/独热编码/序数编码)
- 数据类型转换
- 特征标准化/归一化

**接口**:
```python
handle_missing_values(df, strategy_config) -> DataFrame
handle_outliers(df, method_config) -> DataFrame
encode_features(df, encoding_config) -> DataFrame
convert_data_types(df, conversion_config) -> DataFrame
normalize_features(df, normalization_config) -> DataFrame
```

#### FeatureEngineeringSkill (特征工程技能)

**功能**:
- 日期特征提取 (年/月/日/星期/是否周末等)
- 日期差值计算
- 聚合特征 (按组统计)
- 算术特征 (加减乘除/幂/对数)
- 分箱特征 (等宽/等频分箱)
- 交叉特征
- 比率特征
- 特征选择 (K-Best/方差过滤/相关性过滤/RFE/重要性选择)

**接口**:
```python
generate_features(df, feature_specs) -> DataFrame
select_features(df, target_col, selection_method, params) -> DataFrame
get_feature_statistics(df) -> Dict[str, Any]
```

#### ModelTrainingSkill (模型训练技能)

**支持的模型**:
- LightGBM
- XGBoost
- Random Forest
- Logistic Regression
- Gradient Boosting
- SVM

**功能**:
- 模型训练
- 超参数配置
- 交叉验证
- 模型评估
- 模型持久化

**接口**:
```python
train_model(features_df, labels_df, model_type, params) -> ModelArtifact
evaluate_model(model_artifact, test_features_df, test_labels_df, metrics) -> Dict
save_model(model_artifact, save_path)
load_model(model_path) -> ModelArtifact
```

#### PredictionSkill (预测技能)

**功能**:
- 生成预测
- 计算预测概率
- 格式化输出
- 保存多种格式 (CSV/Excel/Parquet/JSON)

**接口**:
```python
generate_prediction(model_artifact, test_features_df) -> DataFrame
format_output(predictions_df, original_data_df, output_config) -> str
get_prediction_summary(predictions_df) -> Dict[str, Any]
```

#### FeedbackAnalysisSkill (反馈分析技能)

**功能**:
- 指标分析
- 阈值比较
- 生成改进建议
- 工作流健康检查
- 可选 LLM 集成用于高级推理

**接口**:
```python
analyze_metrics(metrics, thresholds) -> str
suggest_adjustments(problem_description, context) -> Dict
evaluate_workflow_health(workflow_state) -> Dict
```

### 4. 记忆系统

**ShortTermMemory (短期记忆)**:

存储当前任务的执行上下文，包括：
- 任务上下文
- 工作流进度
- 中间结果
- 决策历史

```python
set_context(key, value)
get_context(key, default)
update_progress(stage, status, details)
store_result(key, result)
record_decision(decision, reasoning, metadata)
```

### 5. 配置系统

支持多层级配置：

1. **环境变量** (.env 文件)
2. **YAML 配置文件** (workflow_config.yaml)
3. **代码配置** (Python Dict)

配置优先级：代码配置 > YAML 配置 > 环境变量 > 默认值

### 6. 反馈与自修正机制

```
执行阶段
   ↓
获取结果
   ↓
评估指标 ←──────┐
   ↓            │
达标? ──否→ 分析原因
   ↓            │
   是           ↓
   ↓      生成调整建议
继续           │
              ↓
        应用调整/回溯
              │
              └──── (重试)
```

**调整策略**:
- **继续** (continue): 指标达标，继续下一阶段
- **调整参数** (adjust_parameters): 修改当前阶段参数重试
- **回溯** (backtrack): 回到之前阶段，应用不同策略
- **停止** (stop): 达到最大迭代次数或无法改进

## 扩展性设计

### 1. 双模式架构设计

系统采用双模式设计，支持固定流程和开放世界两种工作方式：

#### 固定流程模式（当前实现）

**特点**：
- ✅ 已实现：完整的数据挖掘工作流
- 预定义的执行步骤和顺序
- 基于规则的反馈与调整
- 适合标准化、可重复的任务
- 高效、稳定、可预测

**技术实现**：
```python
# 预定义工作流配置
workflow_config = {
    "stages": [
        "data_loading",
        "preprocessing",
        "feature_engineering",
        "model_training",
        "evaluation",
        "prediction"
    ],
    "feedback_loop": {
        "max_iterations": 3,
        "thresholds": {...}
    }
}
```

#### 开放世界模式（未来扩展）

**特点**：
- 🔄 待实现：LLM 驱动的动态工作流
- LLM 自主分析任务需求
- 动态生成执行计划
- 实时调整策略
- 适合探索性、创意性任务

**技术实现方案**：
```python
class LLMOrchestrator:
    """开放世界工作流编排器"""

    def __init__(self, llm_client, skill_registry):
        self.llm = llm_client
        self.skills = skill_registry  # 所有可用技能

    async def execute_task(self, task_description: str):
        """LLM 驱动的任务执行"""

        # 1. 任务理解与分解
        task_plan = await self.llm.generate_plan(
            task=task_description,
            available_skills=self.skills.list()
        )

        # 2. 动态执行循环
        for step in task_plan.steps:
            # LLM 决定下一步行动
            action = await self.llm.decide_next_action(
                current_state=self.context,
                step_description=step
            )

            # 调用相应的技能
            skill = self.skills.get(action.skill_name)
            result = await skill.execute(action.parameters)

            # 更新上下文
            self.context.update(result)

            # LLM 评估是否需要调整
            should_continue = await self.llm.evaluate_progress(
                context=self.context,
                goal=task_description
            )

            if not should_continue:
                break

        return self.context.final_result
```

#### 混合模式设计

```python
class HybridAgent:
    """混合模式代理"""

    def __init__(self):
        self.fixed_workflow = DataMiningWorkflowSkill()
        self.open_orchestrator = LLMOrchestrator()

    async def execute(self, task: str):
        # LLM 判断任务类型
        task_type = await self.classify_task(task)

        if task_type == "standard_data_mining":
            # 使用固定流程（快速、稳定）
            return self.fixed_workflow.run(task)

        elif task_type == "exploratory":
            # 使用开放流程（灵活、创新）
            return await self.open_orchestrator.execute_task(task)

        else:
            # 混合模式：固定框架 + LLM 增强
            base_result = self.fixed_workflow.run(task)
            enhanced = await self.open_orchestrator.enhance(base_result)
            return enhanced
```

### 2. 模块化技能系统

所有技能遵循统一接口，可被两种模式共享：

```python
class BaseSkill(ABC):
    """技能基类"""

    @abstractmethod
    def execute(self, **kwargs):
        """执行技能操作"""
        pass

    def get_metadata(self) -> Dict:
        """返回技能描述（供 LLM 理解）"""
        return {
            "name": self.__class__.__name__,
            "description": self.__doc__,
            "parameters": self.get_parameters_schema(),
            "returns": self.get_return_schema()
        }
```

### 3. LLM 集成架构

```python
class LLMClient:
    """LLM 客户端抽象层"""

    async def generate_plan(self, task: str, context: Dict) -> Plan:
        """生成任务执行计划"""
        pass

    async def decide_next_action(self, state: State) -> Action:
        """决定下一步行动"""
        pass

    async def evaluate_progress(self, context: Dict, goal: str) -> bool:
        """评估任务进展"""
        pass

    async def reflect_and_adjust(self, history: List, error: Exception) -> Strategy:
        """反思并调整策略"""
        pass
```

支持多种 LLM 后端：
- OpenAI GPT-4
- Anthropic Claude
- 本地部署模型
- 自定义 API

### 4. 技能注册表

```python
class SkillRegistry:
    """技能注册中心"""

    def __init__(self):
        self._skills = {}

    def register(self, skill: BaseSkill):
        """注册新技能"""
        metadata = skill.get_metadata()
        self._skills[metadata['name']] = {
            'skill': skill,
            'metadata': metadata
        }

    def list_for_llm(self) -> str:
        """生成供 LLM 理解的技能列表"""
        descriptions = []
        for name, info in self._skills.items():
            meta = info['metadata']
            descriptions.append(
                f"- {name}: {meta['description']}\n"
                f"  Parameters: {meta['parameters']}\n"
                f"  Returns: {meta['returns']}"
            )
        return "\n".join(descriptions)
```

### 5. 添加自定义 Skill

```python
class CustomSkill(BaseSkill):
    """自定义技能示例"""

    def __init__(self, logger=None):
        self.logger = logger or logging.getLogger(__name__)

    def execute(self, df: pd.DataFrame, params: Dict) -> pd.DataFrame:
        """执行自定义逻辑"""
        self.logger.info("Executing custom operation")
        # ... 处理逻辑
        return df

    def get_metadata(self) -> Dict:
        return {
            "name": "CustomSkill",
            "description": "Performs custom data transformation",
            "parameters": {
                "df": "pandas.DataFrame",
                "params": "Dict with custom config"
            },
            "returns": "Transformed pandas.DataFrame"
        }

# 在系统中注册
registry = SkillRegistry()
registry.register(CustomSkill())

# 固定流程中使用
workflow.custom_skill = CustomSkill()

# 开放流程中自动发现
# LLM 可以通过 registry.list_for_llm() 了解并调用此技能
```

### 6. 未来路线图

#### Phase 1: 增强固定流程（已完成）
- ✅ 完整的数据挖掘工作流
- ✅ 基于规则的反馈机制
- ✅ 模块化技能系统

#### Phase 2: LLM 集成准备（进行中）
- 🔄 统一技能接口
- 🔄 技能元数据标准化
- 🔄 LLM 客户端抽象层

#### Phase 3: 混合模式（规划中）
- 📋 LLM 辅助的参数优化
- 📋 智能异常处理
- 📋 自适应策略调整

#### Phase 4: 完全开放世界（未来）
- 📋 LLM Orchestrator 实现
- 📋 动态工作流生成
- 📋 多 Agent 协作
- 📋 复杂任务分解与规划

## 性能优化

### 1. 数据处理优化
- 使用 Pandas 向量化操作
- 避免循环处理大数据
- 使用适当的数据类型

### 2. 模型训练优化
- 支持 GPU 加速 (XGBoost, LightGBM)
- 并行化参数搜索
- 早停策略

### 3. 内存优化
- 及时释放中间变量
- 使用生成器处理大文件
- 分块处理数据

## 最佳实践

### 1. 数据准备
- 确保数据编码一致
- 检查数据质量
- 准备详细的 table_specs

### 2. 特征工程
- 先生成领域特定特征
- 使用特征选择减少维度
- 记录特征工程逻辑

### 3. 模型选择
- LightGBM: 大规模数据，速度优先
- XGBoost: 中小规模数据，性能优先
- Random Forest: 稳健性优先

### 4. 调试
- 查看详细日志
- 使用较小数据集测试
- 逐步验证每个阶段

## 总结

GenericDataMiningAgent 采用了现代化的 Agent 架构设计，具有以下优势：

1. **模块化**: 每个技能独立，易于测试和维护
2. **可配置**: 灵活的配置系统适应不同场景
3. **智能化**: 自动反馈和调整机制
4. **可扩展**: 易于添加新功能和集成 LLM
5. **工程化**: 完善的日志、错误处理和状态管理
6. **双模式**: 支持固定流程与开放世界两种执行方式

### 核心设计理念

```
        固定流程模式 (━━━)          开放世界模式 (┄┄┄)

         预定义步骤                   动态生成
         规则驱动                     LLM 驱动
         高效稳定       ←→ 混合 ←→     灵活创新
         数据挖掘                     复杂任务

              ╲                       ╱
               ╲                     ╱
                ╲                   ╱
                 ╲                 ╱
                  ﹀───────────────﹀
                   统一技能层 (Skills)
```

### 当前状态与未来愿景

**当前实现** (v1.0):
- ✅ 完整的数据挖掘固定流程
- ✅ 6 大核心技能模块
- ✅ 反馈与自修正机制
- ✅ 模块化可扩展架构

**未来扩展** (v2.0+):
- 🔄 LLM 集成框架
- 📋 开放世界工作流
- 📋 混合模式支持
- 📋 多 Agent 协作

这个架构不仅满足当前数据挖掘任务的需求，更为未来扩展到更复杂的开放世界任务奠定了坚实基础。通过统一的技能接口和灵活的编排机制，系统可以无缝地在固定流程和开放世界之间切换，实现最佳的任务执行效果。
