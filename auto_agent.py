"""Automatic Agent - Non-interactive version with command line arguments"""
import sys
import asyncio
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from agent.data_mining_agent import DataMiningAgent
from utils.config import Config
from utils.logger import setup_logger
from utils.data_analyzer import DataAnalyzer


async def run_auto_agent(task_description: str, data_path: str, verbose: bool = True, max_iterations: int = None):
    """
    Run the automatic agent

    Args:
        task_description: Natural language description of the task
        data_path: Path to data directory
        verbose: Whether to print detailed logs
        max_iterations: Maximum number of optimization iterations (overrides config if provided)

    Returns:
        Result dictionary
    """
    # Setup logger
    logger = setup_logger('auto_agent', level='INFO' if verbose else 'WARNING')

    # Load configuration
    config = Config()

    # Override max_iterations if provided
    if max_iterations is not None:
        config.set('workflow.max_iterations', max_iterations)
        logger.info(f"使用命令行指定的最大迭代次数: {max_iterations}")

    if verbose:
        print("\n" + "="*60)
        print("自动化数据挖掘Agent")
        print("="*60)
        print(f"任务: {task_description}")
        print(f"数据路径: {data_path}")
        print(f"最大迭代次数: {config.get('workflow.max_iterations', 3)}")
        print("="*60 + "\n")

    # Initialize DataAnalyzer with config
    logger.info("初始化智能数据分析器...")
    analyzer = DataAnalyzer(config=config)

    # Verify data path
    if not Path(data_path).exists():
        logger.error(f"数据路径不存在: {data_path}")
        return {'status': 'error', 'reason': f'Data path not found: {data_path}'}

    # Auto-generate configuration using LLM
    logger.info("使用LLM分析数据并生成配置...")
    try:
        data_info, preferences = await analyzer.auto_generate_config(
            data_path=data_path,
            task_description=task_description
        )
    except Exception as e:
        import traceback
        logger.error(f"生成配置失败: {e}")
        logger.error(f"详细错误信息:\n{traceback.format_exc()}")
        return {'status': 'error', 'reason': str(e)}

    if verbose:
        print("\n" + "-"*60)
        print("配置生成完成,开始执行任务...")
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

    if verbose:
        # Print report
        print("\n" + "="*60)
        print("任务执行报告")
        print("="*60)
        print(result['report'])

        # Print status
        print("\n" + "="*60)
        if result['status'] == 'success':
            logger.info("✓ 任务完成成功!")
            output_file = f"{preferences.get('output_path', './output')}/{preferences.get('output_filename', 'predictions.csv')}"
            print(f"输出文件: {output_file}")
        elif result['status'] == 'partial':
            logger.warning(f"⚠ 任务部分完成: {result.get('reason', 'Performance below threshold')}")
            output_file = f"{preferences.get('output_path', './output')}/{preferences.get('output_filename', 'predictions.csv')}"
            print(f"输出文件: {output_file}")
            print("注意: 模型性能未达到预设阈值，但已生成预测结果。")
        else:
            logger.error(f"✗ 任务失败: {result.get('reason', 'Unknown')}")
        print("="*60)

    return result


def main():
    """Command line entry point"""
    parser = argparse.ArgumentParser(
        description='自动化数据挖掘Agent - 根据自然语言自动生成配置'
    )
    parser.add_argument(
        '--task',
        type=str,
        help='任务描述 (例如: "预测下月电费逾期用户")'
    )
    parser.add_argument(
        '--data-path',
        type=str,
        default='./data/feerisk',
        help='数据目录路径 (默认: ./data/feerisk)'
    )
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='安静模式,减少输出'
    )
    parser.add_argument(
        '--max-iterations',
        type=int,
        default=None,
        help='最大迭代次数 (覆盖配置文件和环境变量的设置)'
    )

    args = parser.parse_args()

    # Run agent
    result = asyncio.run(run_auto_agent(
        task_description=args.task,
        data_path=args.data_path,
        verbose=not args.quiet,
        max_iterations=args.max_iterations
    ))

    # Exit code based on result
    # Both 'success' and 'partial' are considered successful completions
    sys.exit(0 if result.get('status') in ['success', 'partial'] else 1)


if __name__ == '__main__':
    main()
