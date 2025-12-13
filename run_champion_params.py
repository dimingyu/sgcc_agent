"""使用冠军方案参数运行数据挖掘任务"""
import sys
import asyncio
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from agent.data_mining_agent import DataMiningAgent
from utils.config import Config
from utils.logger import setup_logger


async def main():
    """使用冠军方案的参数配置运行任务"""

    # Setup logger
    logger = setup_logger('champion_run', level='INFO')

    print("\n" + "="*70)
    print("使用冠军方案参数运行数据挖掘任务")
    print("="*70)

    # Load configuration
    config = Config()

    # 设置为1次迭代，因为我们使用最优参数
    config.set('workflow.max_iterations', 1)

    # Initialize agent
    agent = DataMiningAgent(config=config, logger=logger)

    # 手动定义数据信息（从之前的自动生成结果）
    data_info = {
        "data_path": "data/split_tables_complex",
        "table_specs": [
            {"filename": "campaign_history.csv", "format": "csv", "table_name": "campaign_history", "encoding": "utf-8"},
            {"filename": "client_financials.csv", "format": "csv", "table_name": "client_financials", "encoding": "utf-8"},
            {"filename": "client_demographics.csv", "format": "csv", "table_name": "client_demographics", "encoding": "utf-8"},
            {"filename": "target_label.csv", "format": "csv", "table_name": "target_label", "encoding": "utf-8"},
            {"filename": "macro_monthly.csv", "format": "csv", "table_name": "macro_monthly", "encoding": "utf-8"},
            {"filename": "campaign_current.csv", "format": "csv", "table_name": "campaign_current", "encoding": "utf-8"},
            {"filename": "macro_quarterly.csv", "format": "csv", "table_name": "macro_quarterly", "encoding": "utf-8"},
            {"filename": "macro_daily.csv", "format": "csv", "table_name": "macro_daily", "encoding": "utf-8"}
        ],
        "join_specs": [
            {"left_table": "campaign_history", "right_table": "client_financials", "left_on": "client_id", "right_on": "client_id", "how": "left"},
            {"left_table": "result", "right_table": "client_demographics", "left_on": "client_id", "right_on": "client_id", "how": "left"},
            {"left_table": "result", "right_table": "target_label", "left_on": "client_id", "right_on": "client_id", "how": "left"},
            {"left_table": "result", "right_table": "macro_monthly", "left_on": "client_id", "right_on": "client_id", "how": "left"},
            {"left_table": "result", "right_table": "campaign_current", "left_on": "client_id", "right_on": "client_id", "how": "left"},
            {"left_table": "result", "right_table": "macro_quarterly", "left_on": "client_id", "right_on": "client_id", "how": "left"},
            {"left_table": "result", "right_table": "macro_daily", "left_on": "client_id", "right_on": "client_id", "how": "left"}
        ],
        "target_column": "subscribe"
    }

    # 使用冠军方案的参数
    preferences = {
        "model_type": "lightgbm",
        "model_params": {
            "num_leaves": 31,           # 2**5-1
            "reg_alpha": 0.25,          # L1 正则化
            "reg_lambda": 0.25,         # L2 正则化
            "max_depth": -1,            # 不限制深度
            "learning_rate": 0.005,     # 小学习率
            "min_child_samples": 3,     # 最小叶子样本数
            "n_estimators": 2000,       # 大量树
            "subsample": 1.0,           # 100% 样本
            "colsample_bytree": 1.0,    # 100% 特征
            "objective": "binary",
            "random_state": 2022,
            "verbose": -1
        },
        "thresholds": {
            "f1_score": 0.85,
            "recall": 0.80,
            "precision": 0.80
        },
        "output_path": "./output",
        "output_filename": "predictions_champion.csv",
        "max_iterations": 1,
        "missing_values": {
            "strategy": "mean",
            "column_strategies": {}
        },
        "encoding": {
            "column_encodings": {
                "education": {
                    "method": "ordinal",
                    "order": ["unknown", "illiterate", "basic.4y", "basic.6y", "basic.9y", "high.school", "university.degree", "professional.course"]
                },
                "job": {
                    "method": "label"
                },
                "marital": {
                    "method": "label"
                },
                "month": {
                    "method": "ordinal",
                    "order": ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
                },
                "day_of_week": {
                    "method": "ordinal",
                    "order": ["mon", "tue", "wed", "thu", "fri"]
                },
                "poutcome": {
                    "method": "ordinal",
                    "order": ["nonexistent", "failure", "success"]
                },
                "default": {
                    "method": "ordinal",
                    "order": ["unknown", "no", "yes"]
                },
                "housing": {
                    "method": "ordinal",
                    "order": ["unknown", "no", "yes"]
                },
                "loan": {
                    "method": "ordinal",
                    "order": ["unknown", "no", "yes"]
                },
                "contact": {
                    "method": "label"
                }
            }
        },
        "features": [],  # 不使用额外特征工程，与冠军方案一致
        "feature_selection": {
            "method": "none"  # 不进行特征选择
        }
    }

    # Execute task
    logger.info("开始执行任务...")
    result = agent.execute_task(
        task_description="使用冠军方案参数预测逾期风险",
        data_info=data_info,
        preferences=preferences
    )

    # Print report
    print("\n" + "="*70)
    print("任务执行报告")
    print("="*70)
    print(result['report'])

    # Print status
    print("\n" + "="*70)
    if result['status'] == 'success':
        print("✓ 任务完成成功!")
        print(f"输出文件: {preferences['output_path']}/{preferences['output_filename']}")
    elif result['status'] == 'partial':
        print(f"⚠ 任务部分完成")
        print(f"输出文件: {preferences['output_path']}/{preferences['output_filename']}")
        print("注意: 模型性能未达到预设阈值，但已生成预测结果。")
    else:
        print(f"✗ 任务失败: {result.get('reason', 'Unknown')}")
    print("="*70)

    return result


if __name__ == '__main__':
    result = asyncio.run(main())
    sys.exit(0 if result.get('status') in ['success', 'partial'] else 1)
