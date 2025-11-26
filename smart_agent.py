"""Smart Agent Entry - Automatically generate config from natural language"""
import sys
import asyncio
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from agent.data_mining_agent import DataMiningAgent
from utils.config import Config
from utils.logger import setup_logger
from utils.data_analyzer import DataAnalyzer


async def main():
    """Main execution with automatic config generation"""
    # Setup logger
    logger = setup_logger('smart_agent', level='INFO')

    # Load configuration
    config = Config()

    # Initialize DataAnalyzer with config
    logger.info("初始化智能数据分析器...")
    analyzer = DataAnalyzer(config=config)

    # Get user input
    print("\n" + "="*60)
    print("智能数据挖掘Agent - 自动配置生成器")
    print("="*60)

    # Task description
    task_description = input("\n请描述您的任务 (例如: 预测下月电费逾期用户): ").strip()
    if not task_description:
        task_description = "预测下月电费逾期用户"
        print(f"使用默认任务: {task_description}")

    # Data path
    data_path = input("请输入数据目录路径 (默认: ./data/feerisk): ").strip()
    if not data_path:
        data_path = "./data/feerisk"
        print(f"使用默认路径: {data_path}")

    # Verify data path exists
    if not Path(data_path).exists():
        logger.error(f"数据路径不存在: {data_path}")
        return

    print("\n" + "-"*60)
    logger.info("正在使用LLM分析数据并生成配置...")
    print("-"*60)

    # Auto-generate configuration using LLM
    try:
        data_info, preferences = await analyzer.auto_generate_config(
            data_path=data_path,
            task_description=task_description
        )
    except Exception as e:
        logger.error(f"生成配置失败: {e}")
        import traceback
        traceback.print_exc()
        return

    print("\n" + "-"*60)
    logger.info("配置生成完成,开始执行任务...")
    print("-"*60 + "\n")

    # Initialize agent
    logger.info("初始化 DataMiningAgent...")
    agent = DataMiningAgent(config=config, logger=logger)

    # Execute task
    logger.info("开始任务执行...")
    result = agent.execute_task(
        task_description=task_description,
        data_info=data_info,
        preferences=preferences
    )

    # Print report
    print("\n" + "="*60)
    print("任务执行报告")
    print("="*60)
    print(result['report'])

    # Print status
    print("\n" + "="*60)
    if result['status'] == 'success':
        logger.info("✓ 任务完成成功!")
        print(f"输出文件: {preferences.get('output_path', './output')}/{preferences.get('output_filename', 'predictions.csv')}")
    else:
        logger.error(f"✗ 任务失败: {result.get('reason', 'Unknown')}")
    print("="*60)

    return result


if __name__ == '__main__':
    result = asyncio.run(main())
