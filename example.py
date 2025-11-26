"""Example usage of GenericDataMiningAgent"""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from agent.data_mining_agent import DataMiningAgent
from utils.config import Config
from utils.logger import setup_logger


def main():
    """Main example execution"""
    # Setup logger
    logger = setup_logger('example', level='INFO')

    # Load configuration
    config = Config()

    # Initialize agent
    logger.info("Initializing DataMiningAgent...")
    agent = DataMiningAgent(config=config, logger=logger)

    # Define task
    task_description = "预测下月电费逾期用户"

    # Define dataset information
    data_info = {
        'data_path': './data/feerisk',
        'table_specs': [
            {
                'filename': 'user_info.csv',
                'format': 'csv',
                'table_name': 'users',
                'encoding': 'utf-8'
            },
            {
                'filename': 'payment_history.csv',
                'format': 'csv',
                'table_name': 'payments',
                'encoding': 'utf-8'
            },
            {
                'filename': 'labels.csv',
                'format': 'csv',
                'table_name': 'labels',
                'encoding': 'utf-8'
            }
        ],
        'join_specs': [
            {
                'left_table': 'users',
                'right_table': 'payments',
                'left_on': 'user_id',
                'right_on': 'user_id',
                'how': 'left'
            },
            {
                'left_table': 'result',
                'right_table': 'labels',
                'left_on': 'user_id',
                'right_on': 'user_id',
                'how': 'left'
            }
        ],
        'target_column': 'is_overdue'
    }

    # Define preferences
    preferences = {
        'model_type': 'lightgbm',
        'model_params': {
            'n_estimators': 100,
            'learning_rate': 0.05,
            'max_depth': 7,
            'num_leaves': 31
        },
        'thresholds': {
            'f1_score': float(config.get('thresholds.f1_score', 0.85)),
            'recall': 0.80,
            'precision': 0.80
        },
        'output_path': config.get('paths.output', './output'),
        'output_filename': 'fee_risk_predictions.csv',
        'max_iterations': 3,
        # Missing value handling
        'missing_values': {
            'strategy': 'mean',
            'column_strategies': {
                'age': {'strategy': 'median'},
                'income': {'strategy': 'mean'},
                'category': {'strategy': 'mode'}
            }
        },
        # Feature engineering
        'features': [
            {
                'type': 'aggregation',
                'target_col': 'payment_amount',
                'group_by': ['user_id'],
                'agg_funcs': ['mean', 'sum', 'count', 'std']
            },
            {
                'type': 'date_extract',
                'col': 'last_payment_date',
                'components': ['year', 'month', 'dayofweek']
            }
        ],
        'feature_selection': {
            'method': 'k_best',
            'params': {'k': 20}
        }
    }

    # Execute task
    logger.info("Starting task execution...")
    result = agent.execute_task(
        task_description=task_description,
        data_info=data_info,
        preferences=preferences
    )

    # Print report
    print("\n" + result['report'])

    # Print status
    if result['status'] == 'success':
        logger.info("✓ Task completed successfully!")
    else:
        logger.error(f"✗ Task failed: {result.get('reason', 'Unknown')}")

    return result


if __name__ == '__main__':
    result = main()
