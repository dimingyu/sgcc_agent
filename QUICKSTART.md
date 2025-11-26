# 智能Agent快速启动指南

## 🚀 快速开始(3步)

### 1️⃣ 检查依赖
```bash
# 确保已安装依赖
pip install -r requirements.txt

# 验证Ollama服务
curl http://114.212.84.40:57562/api/tags
```

### 2️⃣ 运行测试
```bash
# 测试数据分析器(推荐先运行)
python test_analyzer.py
```

### 3️⃣ 运行智能Agent

**方式A: 交互式 (推荐新手)**
```bash
python smart_agent.py
```
然后按提示输入:
- 任务描述: `预测下月电费逾期用户`
- 数据路径: 直接按回车使用默认路径

**方式B: 命令行 (推荐自动化)**
```bash
python auto_agent.py "预测下月电费逾期用户" --data-path ./data/feerisk
```

---

## 📊 包含的示例数据

项目已包含电费逾期预测的示例数据:

```
data/feerisk/
├── user_info.csv        - 20个用户的基本信息
├── payment_history.csv  - 30条支付历史记录
└── labels.csv          - 20个用户的标签数据
```

**数据字段:**
- `user_info.csv`: user_id, age, income, region, customer_type, account_age_days
- `payment_history.csv`: payment_id, user_id, payment_amount, payment_date, days_late, payment_method
- `labels.csv`: user_id, is_overdue, overdue_amount, risk_score

---

## 🎯 工作流程

```
输入自然语言任务描述
         ↓
LLM自动分析数据文件 (理解列名、类型、关系)
         ↓
自动生成 data_info (表配置、JOIN规则、目标列)
         ↓
自动生成 preferences (模型类型、参数、特征工程)
         ↓
执行数据挖掘流程
         ↓
输出预测结果
```

**传统方式需要手动编写115行配置代码**
**智能方式只需一句话描述任务!** ✨

---

## 📝 使用示例

### 示例1: 默认示例(电费逾期)
```bash
python auto_agent.py "预测下月电费逾期用户"
```

### 示例2: 自定义数据路径
```bash
python auto_agent.py "预测客户流失" --data-path ./data/churn
```

### 示例3: 安静模式(脚本调用)
```bash
python auto_agent.py "信用评分" --data-path ./data/credit --quiet
```

---

## 🔧 配置说明

### LLM配置 (已预设)
- **Model**: qwen3-coder:30b
- **Host**: http://114.212.84.40:57562

### 修改配置
编辑 `src/utils/config.py` 或设置环境变量:
```bash
export OLLAMA_HOST=http://your-host:port
export OLLAMA_MODEL=your-model-name
```

---

## 📂 核心文件

| 文件 | 说明 |
|------|------|
| `smart_agent.py` | 交互式入口程序 |
| `auto_agent.py` | 命令行入口程序 |
| `test_analyzer.py` | 测试数据分析器 |
| `src/utils/data_analyzer.py` | 智能数据分析核心 |
| `example.py` | 原始示例(手动配置方式) |

---

## ⚡ 对比

| 功能 | 传统方式 | 智能方式 |
|------|---------|---------|
| 配置代码 | 115+ 行 | 0 行 |
| 配置时间 | 30+ 分钟 | 1 分钟 |
| 学习成本 | 高 | 低 |
| 易用性 | 需要理解所有参数 | 只需描述任务 |

---

## 🐛 常见问题

**Q: 连接不到Ollama服务?**
```bash
# 检查网络
ping 114.212.84.40

# 检查服务
curl http://114.212.84.40:57562/api/tags
```

**Q: 找不到数据文件?**
```bash
# 检查路径
ls -la ./data/feerisk

# 使用绝对路径
python auto_agent.py "任务" --data-path /absolute/path
```

**Q: 生成的配置不准确?**
- 提供更详细的任务描述
- 确保数据列名清晰易懂
- 手动微调生成的配置

---

## 🎓 下一步

1. 阅读详细文档: [README_AUTO.md](README_AUTO.md)
2. 查看原始项目文档: [README.md](README.md)
3. 了解架构设计: [ARCHITECTURE.md](ARCHITECTURE.md)

---

## 💡 提示

- **首次使用**: 建议先运行 `python test_analyzer.py` 确保环境正常
- **调试模式**: 使用 `smart_agent.py` 可以看到完整的配置生成过程
- **生产环境**: 使用 `auto_agent.py` 可以集成到自动化脚本中

---

**开始你的智能数据挖掘之旅!** 🎉
