"""DataMiningPlanner - Plans and coordinates data mining workflows"""
from typing import Dict, Any, Optional, List
import logging


class DataMiningPlanner:
    """
    Planner for data mining workflows.
    Coordinates the execution of DataMiningWorkflowSkill and makes decisions
    based on feedback.
    """

    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        Initialize DataMiningPlanner

        Args:
            logger: Logger instance
        """
        self.logger = logger or logging.getLogger(__name__)

    def create_workflow_config(
        self,
        task_description: str,
        data_info: Dict[str, Any],
        preferences: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Create workflow configuration from task description

        Args:
            task_description: Natural language task description
            data_info: Information about the dataset
            preferences: User preferences (optional)

        Returns:
            Complete workflow configuration

        Example:
            task_description = "预测下月电费逾期用户"
            data_info = {
                'data_path': './data/feerisk',
                'tables': ['user_info.csv', 'payment_history.csv', 'labels.csv'],
                'target_column': 'is_overdue'
            }
        """
        self.logger.info(f"Creating workflow config for task: {task_description}")

        preferences = preferences or {}

        # Build dataset specification
        dataset_spec = self._build_dataset_spec(data_info)

        # Build preprocessing specification
        preprocessing_spec = self._build_preprocessing_spec(preferences)

        # Build feature engineering specification
        feature_engineering_spec = self._build_feature_engineering_spec(data_info, preferences)

        # Build model specification
        model_spec = self._build_model_spec(preferences)

        # Build evaluation specification
        evaluation_spec = self._build_evaluation_spec(preferences)

        # Build output specification
        output_spec = self._build_output_spec(preferences)

        workflow_config = {
            'task_description': task_description,
            'dataset_spec': dataset_spec,
            'preprocessing_spec': preprocessing_spec,
            'feature_engineering_spec': feature_engineering_spec,
            'model_spec': model_spec,
            'evaluation_spec': evaluation_spec,
            'output_spec': output_spec,
            'max_iterations': preferences.get('max_iterations', 3)
        }

        self.logger.info("Workflow configuration created")
        return workflow_config

    def _build_dataset_spec(self, data_info: Dict[str, Any]) -> Dict[str, Any]:
        """Build dataset specification"""
        return {
            'data_path': data_info.get('data_path', './data'),
            'table_specs': data_info.get('table_specs', []),
            'join_specs': data_info.get('join_specs', []),
            'target_column': data_info.get('target_column', 'label')
        }

    def _build_preprocessing_spec(self, preferences: Dict[str, Any]) -> Dict[str, Any]:
        """Build preprocessing specification with sensible defaults"""
        return {
            'missing_values': preferences.get('missing_values', {
                'strategy': 'mean',
                'column_strategies': {}
            }),
            'outliers': preferences.get('outliers', {
                'columns': [],
                'method': 'iqr',
                'iqr_multiplier': 1.5
            }),
            'encoding': preferences.get('encoding', {
                'column_encodings': {}
            })
        }

    def _build_feature_engineering_spec(
        self,
        data_info: Dict[str, Any],
        preferences: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Build feature engineering specification"""
        return {
            'features': preferences.get('features', []),
            'selection': preferences.get('feature_selection', {
                'method': 'k_best',
                'params': {'k': 20}
            })
        }

    def _build_model_spec(self, preferences: Dict[str, Any]) -> Dict[str, Any]:
        """Build model specification"""
        model_type = preferences.get('model_type', 'lightgbm')

        default_params = {
            'lightgbm': {
                'n_estimators': 100,
                'learning_rate': 0.05,
                'max_depth': 7,
                'num_leaves': 31
            },
            'xgboost': {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': 6
            },
            'random_forest': {
                'n_estimators': 100,
                'max_depth': 10
            }
        }

        return {
            'type': model_type,
            'params': {
                'model_params': preferences.get('model_params', default_params.get(model_type, {})),
                'test_size': preferences.get('test_size', 0.2),
                'random_state': preferences.get('random_state', 42)
            }
        }

    def _build_evaluation_spec(self, preferences: Dict[str, Any]) -> Dict[str, Any]:
        """Build evaluation specification"""
        return {
            'metrics': preferences.get('metrics', ['f1_score', 'recall', 'precision', 'accuracy']),
            'thresholds': preferences.get('thresholds', {
                'f1_score': 0.85,
                'recall': 0.80,
                'precision': 0.80
            })
        }

    def _build_output_spec(self, preferences: Dict[str, Any]) -> Dict[str, Any]:
        """Build output specification"""
        return {
            'output_path': preferences.get('output_path', './output'),
            'filename': preferences.get('output_filename', 'predictions.csv'),
            'format': preferences.get('output_format', 'csv'),
            'model_path': preferences.get('model_path', './output/model.pkl'),
            'include_columns': preferences.get('include_columns', [])
        }

    def validate_config(self, config: Dict[str, Any]) -> tuple[bool, List[str]]:
        """
        Validate workflow configuration

        Args:
            config: Workflow configuration

        Returns:
            Tuple of (is_valid, list of errors)
        """
        errors = []

        # Check required sections
        required_sections = ['dataset_spec', 'model_spec', 'evaluation_spec', 'output_spec']
        for section in required_sections:
            if section not in config:
                errors.append(f"Missing required section: {section}")

        # Validate dataset_spec
        if 'dataset_spec' in config:
            ds = config['dataset_spec']
            if 'data_path' not in ds:
                errors.append("dataset_spec missing 'data_path'")
            if 'table_specs' not in ds:
                errors.append("dataset_spec missing 'table_specs'")

        # Validate model_spec
        if 'model_spec' in config:
            ms = config['model_spec']
            if 'type' not in ms:
                errors.append("model_spec missing 'type'")

        return len(errors) == 0, errors
