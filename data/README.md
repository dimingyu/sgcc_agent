# 测试数据集

本目录包含3个不同场景的测试数据集,用于验证Agent的泛用性。

## 🚀 快速开始

### 1. 生成数据
```bash
python data/generate_datasets.py
```

### 2. 运行测试

#### 任务1: 客户流失预测
```bash
python auto_agent.py "预测客户流失" --data-path data/customer_churn
```

#### 任务2: 信用风险评估
```bash
python auto_agent.py "预测贷款违约风险" --data-path data/credit_risk
```

#### 任务3: 设备故障预测
```bash
python auto_agent.py "预测设备故障" --data-path data/equipment_failure
```

## 📊 数据集详情

### 1. customer_churn/ - 客户流失预测

**场景**: 电信/SaaS服务客户流失预测

**数据文件**:
- `customer_profile.csv` - 客户基本信息(年龄、性别、合同类型等)
- `usage_history.csv` - 使用情况(流量、通话、登录等)
- `churn_labels.csv` - 流失标签(是否流失、风险分数)

**特点**:
- 200条记录
- 流失率约19%
- 包含多维度特征

### 2. credit_risk/ - 信用风险评估

**场景**: 贷款申请违约风险评估

**数据文件**:
- `applicant_info.csv` - 申请人信息(年龄、收入、教育等)
- `credit_history.csv` - 信用历史(信用分、逾期次数等)
- `loan_application.csv` - 贷款申请(金额、期限、用途等)
- `risk_labels.csv` - 风险标签(是否违约、风险分数)

**特点**:
- 200条记录
- 违约率约32%
- 批准率约84%
- 多表关联场景

### 3. equipment_failure/ - 设备故障预测

**场景**: 工业设备预测性维护

**数据文件**:
- `equipment_info.csv` - 设备信息(类型、厂商、安装时间等)
- `sensor_readings.csv` - 传感器读数(温度、振动、压力等)
- `maintenance_history.csv` - 维护历史(维修次数、停机时间等)
- `failure_labels.csv` - 故障标签(是否故障、风险分数)

**特点**:
- 200条记录
- 故障率约5.5%
- 物联网时序场景

## 💡 测试Agent能力

### 测试1: 不同任务描述
```bash
# 同一数据,不同描述
python auto_agent.py "识别高风险客户" --data-path data/customer_churn
python auto_agent.py "客户流失风险评分" --data-path data/customer_churn
```

### 测试2: 交互式使用
```bash
python smart_agent.py
# 输入: 预测客户流失
# 路径: data/customer_churn
```

### 测试3: 查看LLM生成的配置
运行后查看日志,观察Agent如何理解数据并生成配置。

## 🎯 验证要点

1. **数据理解**: Agent能否正确识别表之间的关联关系?
2. **目标识别**: Agent能否从数据中识别出正确的目标列?
3. **特征工程**: Agent能否根据数据特点推荐合适的特征?
4. **模型选择**: Agent能否选择适合的模型类型?
5. **泛用性**: 同样的Agent能否处理不同场景的数据?

## 📝 数据生成逻辑

数据使用合理的概率模型生成:
- **客户流失**: 基于支持电话次数、登录间隔、使用时长等
- **信用风险**: 基于信用分、逾期记录、负债收入比等
- **设备故障**: 基于温度、振动、运行时间、维修历史等

标签不是随机的,而是根据特征计算出来的,确保模型可以学习到规律。

## 🔧 自定义数据

你可以修改 `generate_datasets.py` 来:
- 调整样本数量 (默认200)
- 修改特征分布
- 调整标签比例
- 添加新的数据集

## 📈 预期结果

如果Agent工作正常,应该能够:
- ✅ 自动识别数据文件和表关系
- ✅ 正确选择目标列
- ✅ 生成合理的特征工程配置
- ✅ 训练模型并达到可接受的性能
- ✅ 对3个不同场景都能正常工作

---

**生成数据**: `python data/generate_datasets.py`
**测试Agent**: `python auto_agent.py "任务描述" --data-path data/场景名称`
