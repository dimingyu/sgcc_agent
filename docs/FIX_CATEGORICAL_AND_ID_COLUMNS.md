# 修复：自动处理Categorical特征和ID列

## 问题背景

运行 `python auto_agent.py "预测设备故障" --data-path data/equipment_failure` 时出现两个错误：

### 错误1：特征选择时NaN错误
```
ERROR - Error in feature selection: Input X contains NaN.
SelectKBest does not accept missing values encoded as NaN natively.
```

### 错误2：模型训练时类型错误
```
ERROR - Model training error: could not convert string to float: 'E0081'
```

## 根本原因

1. **Categorical特征未编码**：
   - 数据中有字符串类型的列（如`equipment_type`, `manufacturer`）
   - 预处理阶段只有在preferences中显式配置时才会编码categorical特征
   - LLM生成的preferences通常不包含encoding配置

2. **ID列未处理**：
   - `equipment_id`这样的ID列是字符串类型（如'E0001'）
   - ID列不应该作为特征用于模型训练
   - 如果传给模型会导致类型错误

3. **特征工程引用已删除的列**：
   - LLM生成aggregation features时使用`equipment_id`作为group_by
   - 但ID列会在预处理时被删除，导致特征生成失败

4. **NaN值未处理**：
   - 特征工程生成的某些聚合特征可能包含NaN
   - SelectKBest不接受NaN值

## 解决方案

### 1. 自动检测和处理Categorical特征

修改 [src/skills/data_mining_workflow_skill.py](../src/skills/data_mining_workflow_skill.py) 的`_execute_preprocessing`方法：

```python
# Auto-detect and handle categorical features
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
if target_column and target_column in categorical_cols:
    categorical_cols.remove(target_column)

if categorical_cols:
    # Separate ID columns (typically end with '_id' or named 'id')
    id_cols = [col for col in categorical_cols if col.endswith('_id') or col == 'id']
    non_id_categorical = [col for col in categorical_cols if col not in id_cols]

    # Drop ID columns
    if id_cols:
        self.logger.info(f"Dropping ID columns: {id_cols}")
        df = df.drop(columns=id_cols)

    # Encode other categorical columns using label encoding
    if non_id_categorical:
        for col in non_id_categorical:
            encoding_config['column_encodings'][col] = {'method': 'label'}
        df = self.preprocessor.encode_features(df, encoding_config)
```

**功能**：
- 自动检测所有object/string类型的列
- 识别ID列（以`_id`结尾或名为`id`）并删除
- 对其他categorical列自动应用label encoding

### 2. 特征选择前处理NaN

修改 [src/skills/feature_engineering_skill.py](../src/skills/feature_engineering_skill.py) 的`select_features`方法：

```python
# Check for NaN values and handle them
if X_numeric.isnull().any().any():
    self.logger.warning("Found NaN values in features, filling with column means")
    X_numeric = X_numeric.fillna(X_numeric.mean())
```

**功能**：
- 在特征选择前检查NaN值
- 使用列的均值填充NaN

### 3. 增强配置验证

更新 [src/utils/data_analyzer.py](../src/utils/data_analyzer.py) 的validation：

```python
# Check if group_by columns are not ID columns
elif col.endswith('_id') or col == 'id':
    errors.append(
        f"Feature {i+1}: 不应该使用ID列 '{col}' 作为group_by "
        f"(ID列会在预处理时被删除)"
    )
```

**功能**：
- 检测aggregation配置中是否使用了ID列
- 如果使用了ID列，反思机制会要求LLM修正

### 4. 优化提示词

在preferences生成提示词中添加：

```
- 【不要】在aggregation的group_by中使用ID列(如equipment_id, customer_id等以_id结尾的列)
  因为ID列会在数据预处理阶段被自动删除,使用它们会导致特征生成失败
```

## 修改的文件

1. **[src/skills/data_mining_workflow_skill.py](../src/skills/data_mining_workflow_skill.py)**
   - 添加自动检测和处理categorical特征的逻辑
   - 自动删除ID列
   - 自动编码non-ID categorical列

2. **[src/skills/feature_engineering_skill.py](../src/skills/feature_engineering_skill.py)**
   - 在特征选择前处理NaN值

3. **[src/utils/data_analyzer.py](../src/utils/data_analyzer.py)**
   - 增强preferences验证，检测ID列的使用
   - 优化提示词

## 测试结果

### 之前（失败）

```
ERROR - Error in feature selection: Input X contains NaN.
ERROR - Model training error: could not convert string to float: 'E0081'
✗ Task failed: Model training failed
```

### 之后（成功）

```
INFO - Auto-detected 3 categorical columns: ['equipment_id', 'equipment_type', 'manufacturer']
INFO - Dropping ID columns: ['equipment_id']
INFO - Label encoded column 'equipment_type'
INFO - Label encoded column 'manufacturer'
INFO - Selected 15 features using K-best
INFO - Model training completed. Validation metrics: {'accuracy': 0.925, ...}
⚠ Task partially completed (性能阈值问题，非配置错误)
```

## 自动处理的特性

系统现在能够：

1. **✅ 自动检测categorical特征**：识别所有object/string类型的列
2. **✅ 自动识别ID列**：检测以`_id`结尾或名为`id`的列
3. **✅ 自动删除ID列**：避免ID列被用作特征
4. **✅ 自动编码categorical特征**：对non-ID categorical列应用label encoding
5. **✅ 处理NaN值**：在特征选择前填充NaN
6. **✅ 验证配置**：通过反思机制防止错误配置

## 适用场景

这些改进适用于包含以下特征的数据集：
- Categorical特征（如类别、名称、状态等）
- ID列（如customer_id, equipment_id, order_id等）
- 多表join后可能产生NaN的场景

## 未来改进

1. **更智能的ID检测**：支持更多ID列命名模式（如`CustomerNo`, `Order_Num`等）
2. **更灵活的编码策略**：根据列的基数（cardinality）自动选择label encoding或one-hot encoding
3. **更好的NaN处理**：根据列的特性选择不同的填充策略
4. **保留ID列用于输出**：在预测结果中可以关联回原始ID

## 相关文档

- [docs/REFLECTION_MECHANISM.md](REFLECTION_MECHANISM.md) - 反思机制文档
- [docs/FIX_SUMMARY.md](FIX_SUMMARY.md) - 第一次修复总结
