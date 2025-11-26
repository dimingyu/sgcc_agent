# 反思机制 (Reflection Mechanism)

## 概述

DataAnalyzer现在支持**自动反思机制**，能够在配置生成出错时自动检测并修正错误，最多尝试3次。

## 特性

### 1. 配置验证

系统会自动验证生成的配置：

- **data_info验证**：
  - 检查必需字段是否存在
  - 验证表名是否正确
  - 检查join列是否在对应表中存在
  - 确认目标列是否存在

- **preferences验证**：
  - 验证特征工程配置中的列名
  - 确保所有引用的列都在可用列表中
  - 检查aggregation配置的正确性

### 2. 错误反馈循环

当配置验证失败时：

1. **检测错误**：系统识别所有验证错误
2. **显示错误**：清晰地展示错误信息给用户
3. **反思修正**：将错误信息反馈给LLM，要求修正
4. **重新验证**：验证修正后的配置
5. **重复尝试**：最多重试3次，直到配置正确或达到上限

### 3. 友好的输出

```
🔄 尝试修正preferences配置 (第 2/3 次)...

❌ 配置验证失败,发现 2 个错误:
  - Feature 1: aggregation的target_col 'usage_count' 不在可用列中
  - Feature 2: aggregation的target_col 'duration_minutes' 不在可用列中

✅ 配置验证通过!
```

## 使用方法

### 基本使用

```python
from utils.config import Config
from utils.data_analyzer import DataAnalyzer

# 初始化（默认最多重试3次）
config = Config()
analyzer = DataAnalyzer(config=config)

# 自动生成配置（自动应用反思机制）
data_info, preferences = await analyzer.auto_generate_config(
    data_path="data/customer_churn",
    task_description="预测客户流失"
)
```

### 自定义重试次数

```python
# 设置最多重试5次
analyzer = DataAnalyzer(config=config, max_retries=5)
```

## 验证规则

### data_info验证规则

1. **必需字段检查**：
   - `data_path`
   - `table_specs`
   - `join_specs`
   - `target_column`

2. **Join配置检查**：
   - 左表必须存在（'result'除外）
   - 右表必须存在
   - join列必须在对应表中存在
   - 第二次及后续join必须使用'result'作为left_table

3. **目标列检查**：
   - 目标列必须在某个表中存在

### preferences验证规则

1. **特征工程配置检查**：
   - `aggregation`的`target_col`必须在可用列中
   - `group_by`中的列必须在可用列中
   - 不允许使用不存在的列名

## 实现细节

### 验证函数

```python
def validate_data_info(self, data_info: Dict[str, Any], file_info: Dict[str, Any]) -> List[str]:
    """验证data_info配置，返回错误列表"""

def validate_preferences(self, preferences: Dict[str, Any], available_columns: set) -> List[str]:
    """验证preferences配置，返回错误列表"""
```

### 反思循环

```python
for attempt in range(self.max_retries):
    # 1. 生成配置
    config = await generate_config(...)

    # 2. 验证配置
    errors = validate_config(config)

    # 3. 如果无错误，返回
    if not errors:
        return config

    # 4. 否则，提供反馈并重试
    feedback = create_feedback(errors)
    chat_history.add_user_message(feedback)
```

## 示例场景

### 场景1：列名错误

**第一次生成**（错误）：
```json
{
  "features": [
    {
      "type": "aggregation",
      "target_col": "usage_count",  // 不存在
      "group_by": ["customer_id"],
      "agg_funcs": ["mean"]
    }
  ]
}
```

**错误反馈**：
```
❌ Feature 1: aggregation的target_col 'usage_count' 不在可用列中
可用列: ['customer_id', 'age', 'data_usage_gb', 'call_minutes', ...]
```

**第二次生成**（修正）：
```json
{
  "features": [
    {
      "type": "aggregation",
      "target_col": "data_usage_gb",  // 修正为正确的列名
      "group_by": ["customer_id"],
      "agg_funcs": ["mean"]
    }
  ]
}
```

### 场景2：Join配置错误

**第一次生成**（错误）：
```json
{
  "join_specs": [
    {
      "left_table": "customer_profile",
      "right_table": "usage_history",
      "left_on": "cust_id",  // 列名错误
      "how": "left"
    }
  ]
}
```

**错误反馈**：
```
❌ Join 1: 左表 'customer_profile' 中不存在列 'cust_id'
```

**第二次生成**（修正）：
```json
{
  "join_specs": [
    {
      "left_table": "customer_profile",
      "right_table": "usage_history",
      "left_on": "customer_id",  // 修正为正确的列名
      "how": "left"
    }
  ]
}
```

## 优势

1. **自动化**：无需人工干预，系统自动检测和修正错误
2. **鲁棒性**：即使初始配置有误，也能通过反思机制自动修正
3. **透明性**：清晰地显示错误信息和修正过程
4. **可配置**：支持自定义最大重试次数
5. **容错性**：达到最大重试次数后仍会返回最后一次的配置，而不是完全失败

## 注意事项

1. 反思机制会增加配置生成时间（每次重试需要额外的LLM调用）
2. 如果LLM持续生成错误配置，系统会在达到最大重试次数后返回最后一次的配置
3. 建议在生产环境中设置合理的重试次数（默认3次通常足够）

## 相关文件

- [src/utils/data_analyzer.py](../src/utils/data_analyzer.py) - 反思机制实现
- [test_reflection.py](../test_reflection.py) - 反思机制测试
