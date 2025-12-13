# Copilot 使用说明（为 AI 代码代理量身定制）

下面的说明旨在帮助 AI 代码代理在本仓库中立刻变得高产：关注架构、关键文件、约定、运行/调试命令与可修改点。

1. 项目全局概览
- 入口与用途：本项目实现一个基于 LLM 的数据挖掘 Agent（智能化生成配置并执行完整工作流）。交互入口：`smart_agent.py`（交互式）和 `auto_agent.py`（命令行）。
- 关键目录：
  - `src/agent/`：Agent 高层（`data_mining_agent.py`）——负责规划、执行、报告与内存管理。
  - `src/planner/`：规划器（`data_mining_planner.py`）——把自然语言与 `data_info` 映射为 `workflow_config`。
  - `src/skills/`：技能集合（加载/预处理/特征/训练/预测/反馈分析），核心编排在 `data_mining_workflow_skill.py`。
  - `src/utils/`：配置、日志、LLM 客户端（`SimpleLLMClient`）等。

2. 核心架构与数据流（必须遵循）
- 高层流程：User -> Agent -> Planner -> WorkflowSkill -> Skills -> 输出。
- `workflow_config` 必含的 key（由 Planner 生成且会被 Validator 检查）：`dataset_spec`, `model_spec`, `evaluation_spec`, `output_spec`。参考 `src/planner/data_mining_planner.py`。
- `model_spec` 约定：使用 `type` 指定模型（如 `lightgbm`），把参数放在 `params` 下（训练与参数处理代码依赖此结构）。
- 工作流阶段顺序（在 `DataMiningWorkflowSkill.execute_workflow` 中显式实现）：
  1. data_loading
  2. preprocessing
 3. feature_engineering
 4. model_training
 5. model_evaluation
 6. feedback_analysis
 7. prediction

3. 项目特有约定与常见陷阱（写补丁时要注意）
- 类别列自动检测：在预处理阶段会把 `object` 列当做 categorical，且会识别并 **删除** 以 `_id` 或 `id` 命名的 ID 列（见 `data_mining_workflow_skill.py`）。不要在特征表中依赖这些 id 列。
- 配置合并/调整：反馈分析会返回 `suggestions`，`_apply_adjustments` 会基于 `suggestions['suggestions']` 调整 `workflow_config`（不要改变 `model_spec` 的结构：必须保证 `type` 与 `params` 存在）。
- 日志与内存：Agent 使用 `ShortTermMemory` 存储执行进度与决策（见 `src/memory/short_term_memory.py`），修改内存接口需同时更新 Agent 的 `get_workflow_status` 调用。

4. 运行 / 调试 / 测试 命令（常用且已验证）
- 安装依赖：
```bash
pip install -r requirements.txt
```
- 环境变量：复制并编辑 `.env`（`OLLAMA_HOST`、`OLLAMA_MODEL` 对接 LLM）
```bash
cp .env.example .env
# 编辑 .env 中的 OLLAMA_HOST/OLLAMA_MODEL
```
- 快速验通 LLM：
```bash
curl $OLLAMA_HOST/api/tags
```
- 运行示例与调试：
```bash
python test_analyzer.py        # 测试自动配置生成
python smart_agent.py          # 交互式 Agent
python auto_agent.py "任务描述" --data-path ./data/feerisk
```
- 查看日志：设置 `LOG_LEVEL=DEBUG` 然后运行命令以获得更详细输出。

5. 编辑/补丁指导（采纳时请遵循）
- 优先修改 `planner` 或 `skill` 中的小模块而非跨文件改动：这些模块定义了数据结构约定（`workflow_config`, `model_spec` 等）。
- 当改动 config 结构：务必同时更新 `DataMiningPlanner.create_workflow_config`、`DataMiningWorkflowSkill` 的使用点与 `validate_config` 校验逻辑。
- 增加特性时：在 `src/skills/` 新增 skill，并在 `data_mining_workflow_skill.py` 中注册和调用，保持阶段顺序明确。

6. 关键文件示例引用（便于快速跳转）
- `src/agent/data_mining_agent.py` — 任务生命周期与记忆、报告生成。
- `src/planner/data_mining_planner.py` — `workflow_config` 结构与默认值。
- `src/skills/data_mining_workflow_skill.py` — 工作流编排、重试/回退与反馈循环。
- `src/skills/*_skill.py` — 每个阶段的实现（加载、预处理、特征、训练、预测、反馈）。
- `src/utils/llm_client.py` — LLM 接入点（注意 `.env` 配置）。

7. 小结与互动
- 目标：对任何修改，优先保证 `workflow_config` 的 backward compatibility；避免在单次 PR 中同时修改 Planner 与 WorkflowSkill 的数据契约。
- 我已将仓库中 README 与代码关键点纳入本指南。请告诉我你希望我补充的具体示例（如某个 skill 的典型输入/输出 JSON），我会迭代更新本文件。
