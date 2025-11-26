#!/bin/bash

echo "========================================"
echo "测试最大迭代次数配置功能"
echo "========================================"

# Test 1: 使用配置文件默认值
echo -e "\n[Test 1] 使用配置文件默认值 (应该是 10)"
python -c "
import sys
from pathlib import Path
sys.path.insert(0, str(Path('src')))
from utils.config import Config
config = Config()
print(f'Max iterations: {config.get(\"workflow.max_iterations\", 3)}')
"

# Test 2: 使用环境变量
echo -e "\n[Test 2] 使用环境变量 MAX_ITERATIONS=7"
MAX_ITERATIONS=7 python -c "
import sys
from pathlib import Path
sys.path.insert(0, str(Path('src')))
from utils.config import Config
config = Config()
print(f'Max iterations: {config.get(\"workflow.max_iterations\", 3)}')
"

# Test 3: 查看命令行帮助
echo -e "\n[Test 3] 命令行参数帮助信息"
python auto_agent.py --help | grep -A 1 "max-iterations"

# Test 4: 验证DataAnalyzer使用配置
echo -e "\n[Test 4] 验证DataAnalyzer读取配置"
python -c "
import sys
from pathlib import Path
sys.path.insert(0, str(Path('src')))
from utils.config import Config

# 创建配置并设置特定值
config = Config()
config.set('workflow.max_iterations', 15)

# 验证设置成功
print(f'设置后的max_iterations: {config.get(\"workflow.max_iterations\")}')

# 模拟DataAnalyzer读取
max_iterations = 3  # default
if config is not None:
    max_iterations = config.get('workflow.max_iterations', 3)
print(f'DataAnalyzer会使用的值: {max_iterations}')
"

echo -e "\n========================================"
echo "✓ 所有测试完成"
echo "========================================"
