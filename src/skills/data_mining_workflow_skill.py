"""DataMiningWorkflowSkill - Core workflow orchestration skill"""
from typing import Dict, Any, Optional
import logging
import pandas as pd
from pathlib import Path

from .data_loader_skill import DataLoaderSkill
from .data_preprocessing_skill import DataPreprocessingSkill
from .feature_engineering_skill import FeatureEngineeringSkill
from .model_training_skill import ModelTrainingSkill, ModelArtifact
from .prediction_skill import PredictionSkill
from .feedback_analysis_skill import FeedbackAnalysisSkill


class WorkflowState:
    """Container for workflow execution state"""

    def __init__(self):
        """Initialize workflow state"""
        self.data = {}
        self.models = {}
        self.metrics = {}
        self.predictions = {}
        self.logs = []
        self.current_stage = 'initialized'

    def log(self, message: str, level: str = 'info'):
        """Add log entry"""
        self.logs.append({'level': level, 'message': message, 'stage': self.current_stage})


class DataMiningWorkflowSkill:
    """
    Core workflow skill that orchestrates the entire data mining process.
    This skill coordinates all other skills to execute a complete workflow.
    """

    def __init__(self, logger: Optional[logging.Logger] = None, llm_client=None):
        """
        Initialize DataMiningWorkflowSkill

        Args:
            logger: Logger instance
            llm_client: LLM client for feedback analysis
        """
        self.logger = logger or logging.getLogger(__name__)

        # Initialize all component skills
        self.data_loader = DataLoaderSkill(logger=self.logger)
        self.preprocessor = DataPreprocessingSkill(logger=self.logger)
        self.feature_engineer = FeatureEngineeringSkill(logger=self.logger)
        self.model_trainer = ModelTrainingSkill(logger=self.logger)
        self.predictor = PredictionSkill(logger=self.logger)
        self.feedback_analyzer = FeedbackAnalysisSkill(logger=self.logger, llm_client=llm_client)

    def execute_workflow(self, workflow_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute complete data mining workflow

        Args:
            workflow_config: Complete workflow configuration including:
                - dataset_spec: Data source and table specifications
                - preprocessing_spec: Preprocessing configuration
                - feature_engineering_spec: Feature engineering configuration
                - model_spec: Model training configuration
                - evaluation_spec: Evaluation metrics and thresholds
                - output_spec: Output configuration
                - max_iterations: Maximum number of retry iterations (default: 3)

        Returns:
            Dictionary with workflow execution results including:
                - status: 'success', 'failed', or 'partial'
                - final_metrics: Final model performance metrics
                - output_path: Path to prediction output file
                - model_path: Path to saved model
                - logs: Execution logs

        Example workflow_config:
            {
                'dataset_spec': {
                    'data_path': './data',
                    'table_specs': [...],
                    'join_specs': [...]
                },
                'preprocessing_spec': {
                    'missing_values': {...},
                    'outliers': {...},
                    'encoding': {...}
                },
                'feature_engineering_spec': {
                    'features': [...],
                    'selection': {...}
                },
                'model_spec': {
                    'type': 'lightgbm',
                    'params': {...}
                },
                'evaluation_spec': {
                    'metrics': ['f1_score', 'recall', 'precision'],
                    'thresholds': {'f1_score': 0.85}
                },
                'output_spec': {
                    'output_path': './output',
                    'filename': 'predictions.csv'
                }
            }
        """
        self.logger.info("=" * 80)
        self.logger.info("开始执行数据挖掘工作流")
        self.logger.info("=" * 80)

        # Initialize workflow state
        state = WorkflowState()
        max_iterations = workflow_config.get('max_iterations', 3)
        current_iteration = 0

        # Main workflow loop with retry logic
        while current_iteration < max_iterations:
            current_iteration += 1
            self.logger.info(f"\n--- 第 {current_iteration}/{max_iterations} 次迭代 ---")

            try:
                # Stage 1: Data Loading
                state.current_stage = 'data_loading'
                data_result = self._execute_data_loading(workflow_config, state)
                if not data_result['success']:
                    return self._create_failure_result(state, "Data loading failed")

                # Stage 2: Data Preprocessing
                state.current_stage = 'preprocessing'
                preprocess_result = self._execute_preprocessing(workflow_config, state)
                if not preprocess_result['success']:
                    return self._create_failure_result(state, "Preprocessing failed")

                # Stage 3: Feature Engineering
                state.current_stage = 'feature_engineering'
                feature_result = self._execute_feature_engineering(workflow_config, state)
                if not feature_result['success']:
                    return self._create_failure_result(state, "Feature engineering failed")

                # Stage 4: Model Training
                state.current_stage = 'model_training'
                training_result = self._execute_model_training(workflow_config, state)
                if not training_result['success']:
                    return self._create_failure_result(state, "Model training failed")

                # Stage 5: Model Evaluation
                state.current_stage = 'model_evaluation'
                eval_result = self._execute_evaluation(workflow_config, state)

                # Stage 6: Feedback Analysis
                state.current_stage = 'feedback_analysis'
                feedback_result = self._execute_feedback_analysis(workflow_config, state, eval_result)

                # Check if we should continue, adjust, or stop
                if feedback_result['action'] == 'continue':
                    # Success! Generate predictions
                    state.current_stage = 'prediction'
                    pred_result = self._execute_prediction(workflow_config, state)

                    return self._create_success_result(state, pred_result)

                elif feedback_result['action'] == 'stop':
                    self.logger.warning("反馈分析建议停止")
                    return self._create_partial_result(state, feedback_result['reasoning'])

                elif feedback_result['action'] == 'adjust_parameters':
                    # Apply suggested adjustments and retry
                    self.logger.info("应用参数调整进行下一次迭代")
                    workflow_config = self._apply_adjustments(workflow_config, feedback_result)

                elif feedback_result['action'] == 'backtrack':
                    # Backtrack to earlier stage
                    self.logger.info(f"回退到 {feedback_result['stage']} 阶段")
                    workflow_config = self._apply_adjustments(workflow_config, feedback_result)

            except Exception as e:
                self.logger.error(f"第 {current_iteration} 次迭代出错: {str(e)}", exc_info=True)
                state.log(f"错误: {str(e)}", level='error')

        # Max iterations reached
        self.logger.warning(f"已达到最大迭代次数 ({max_iterations})")
        return self._create_partial_result(state, "已达到最大迭代次数但未满足阈值")

    def _execute_data_loading(self, config: Dict[str, Any], state: WorkflowState) -> Dict[str, Any]:
        """执行数据加载阶段"""
        self.logger.info("\n[阶段 1] 数据加载")
        state.log("开始数据加载")

        try:
            dataset_spec = config['dataset_spec']
            data_path = dataset_spec['data_path']
            table_specs = dataset_spec['table_specs']

            # Load tables
            loaded_tables = self.data_loader.load_data(data_path, table_specs)

            if not loaded_tables:
                return {'success': False, 'error': 'No tables loaded'}

            # Join tables if specified
            if 'join_specs' in dataset_spec and dataset_spec['join_specs']:
                merged_df = self.data_loader.join_tables(loaded_tables, dataset_spec['join_specs'])
                state.data['merged'] = merged_df
            else:
                # Use the first table if no joins specified
                state.data['merged'] = list(loaded_tables.values())[0]

            state.log(f"Data loaded: {len(state.data['merged'])} rows, {len(state.data['merged'].columns)} columns")
            return {'success': True}

        except Exception as e:
            self.logger.error(f"Data loading error: {str(e)}")
            return {'success': False, 'error': str(e)}

    def _execute_preprocessing(self, config: Dict[str, Any], state: WorkflowState) -> Dict[str, Any]:
        """Execute preprocessing stage"""
        self.logger.info("\n[Stage 2] Data Preprocessing")
        state.log("开始数据预处理")

        try:
            preprocess_spec = config.get('preprocessing_spec', {})
            df = state.data['merged'].copy()
            target_column = config.get('dataset_spec', {}).get('target_column')

            # Handle missing values
            if 'missing_values' in preprocess_spec:
                df = self.preprocessor.handle_missing_values(df, preprocess_spec['missing_values'])

            # Handle outliers
            if 'outliers' in preprocess_spec:
                df = self.preprocessor.handle_outliers(df, preprocess_spec['outliers'])

            # Convert data types
            if 'type_conversion' in preprocess_spec:
                df = self.preprocessor.convert_data_types(df, preprocess_spec['type_conversion'])

            # Auto-detect and handle categorical features
            # Find all object/string type columns (excluding target)
            categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
            if target_column and target_column in categorical_cols:
                categorical_cols.remove(target_column)

            if categorical_cols:
                self.logger.info(f"自动检测到 {len(categorical_cols)} 个分类列: {categorical_cols}")

                # Separate ID columns (typically end with '_id' or named 'id')
                id_cols = [col for col in categorical_cols if col.endswith('_id') or col == 'id']
                non_id_categorical = [col for col in categorical_cols if col not in id_cols]

                # Drop ID columns as they shouldn't be used as features
                if id_cols:
                    self.logger.info(f"删除 ID 列: {id_cols}")
                    df = df.drop(columns=id_cols)

                # Encode other categorical columns using label encoding
                if non_id_categorical:
                    encoding_config = preprocess_spec.get('encoding', {'column_encodings': {}})

                    # Add auto-detected categorical columns to encoding config
                    for col in non_id_categorical:
                        if col not in encoding_config.get('column_encodings', {}):
                            if 'column_encodings' not in encoding_config:
                                encoding_config['column_encodings'] = {}
                            encoding_config['column_encodings'][col] = {'method': 'label'}

                    df = self.preprocessor.encode_features(df, encoding_config)
            elif 'encoding' in preprocess_spec:
                # Use explicit encoding config if provided
                df = self.preprocessor.encode_features(df, preprocess_spec['encoding'])

            # Normalize features
            if 'normalization' in preprocess_spec:
                df = self.preprocessor.normalize_features(df, preprocess_spec['normalization'])

            state.data['preprocessed'] = df
            state.log(f"Preprocessing completed: {len(df)} rows, {len(df.columns)} columns")
            return {'success': True}

        except Exception as e:
            self.logger.error(f"Preprocessing error: {str(e)}")
            return {'success': False, 'error': str(e)}

    def _execute_feature_engineering(self, config: Dict[str, Any], state: WorkflowState) -> Dict[str, Any]:
        """Execute feature engineering stage"""
        self.logger.info("\n[Stage 3] Feature Engineering")
        state.log("开始特征工程")

        try:
            feature_spec = config.get('feature_engineering_spec', {})
            df = state.data['preprocessed'].copy()

            # Generate features
            if 'features' in feature_spec:
                df = self.feature_engineer.generate_features(df, feature_spec['features'])

            # Feature selection
            if 'selection' in feature_spec:
                selection_config = feature_spec['selection']
                target_col = config['dataset_spec'].get('target_column', 'label')

                if target_col in df.columns:
                    df = self.feature_engineer.select_features(
                        df,
                        target_col,
                        selection_config.get('method', 'k_best'),
                        selection_config.get('params', {})
                    )

            state.data['final'] = df
            state.log(f"Feature engineering completed: {len(df.columns)} features")
            return {'success': True}

        except Exception as e:
            self.logger.error(f"Feature engineering error: {str(e)}")
            return {'success': False, 'error': str(e)}

    def _execute_model_training(self, config: Dict[str, Any], state: WorkflowState) -> Dict[str, Any]:
        """Execute model training stage"""
        self.logger.info("\n[Stage 4] Model Training")
        state.log("开始模型训练")

        try:
            model_spec = config['model_spec']
            df = state.data['final']
            target_col = config['dataset_spec'].get('target_column', 'label')

            if target_col not in df.columns:
                return {'success': False, 'error': f"Target column '{target_col}' not found"}

            # Separate features and target
            X = df.drop(columns=[target_col])
            y = df[target_col]

            # Train model
            model_artifact = self.model_trainer.train_model(
                X, y,
                model_spec.get('type', 'lightgbm'),
                model_spec.get('params', {})
            )

            state.models['trained'] = model_artifact
            state.metrics['training'] = model_artifact.metrics
            state.log(f"Model trained: {model_artifact.model_type}")
            return {'success': True}

        except Exception as e:
            self.logger.error(f"Model training error: {str(e)}")
            return {'success': False, 'error': str(e)}

    def _execute_evaluation(self, config: Dict[str, Any], state: WorkflowState) -> Dict[str, Any]:
        """Execute model evaluation stage"""
        self.logger.info("\n[Stage 5] Model Evaluation")

        try:
            eval_spec = config.get('evaluation_spec', {})
            metrics = state.models['trained'].metrics

            state.metrics['evaluation'] = metrics
            return {
                'success': True,
                'metrics': metrics,
                'thresholds': eval_spec.get('thresholds', {})
            }

        except Exception as e:
            self.logger.error(f"Evaluation error: {str(e)}")
            return {'success': False, 'error': str(e)}

    def _execute_feedback_analysis(
        self,
        config: Dict[str, Any],
        state: WorkflowState,
        eval_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute feedback analysis stage"""
        self.logger.info("\n[Stage 6] Feedback Analysis")

        try:
            metrics = eval_result['metrics']
            thresholds = eval_result['thresholds']

            # Analyze metrics
            feedback = self.feedback_analyzer.analyze_metrics(metrics, thresholds)
            self.logger.info(f"\n{feedback}")

            # Check if metrics meet thresholds
            meets_thresholds = all(
                metrics.get(metric, 0) >= threshold
                for metric, threshold in thresholds.items()
            )

            if meets_thresholds:
                return {'action': 'continue', 'reasoning': 'All metrics meet thresholds'}

            # Get adjustment suggestions
            problem_desc = f"Metrics do not meet thresholds: {metrics}"
            context = {
                'current_metrics': metrics,
                'workflow_stage': state.current_stage,
                'previous_attempts': []
            }

            suggestions = self.feedback_analyzer.suggest_adjustments(problem_desc, context)

            # Log LLM suggestions if available
            if 'llm_suggestions' in suggestions and suggestions['llm_suggestions']:
                self.logger.info("\n" + "="*60)
                self.logger.info("LLM 专家建议：")
                self.logger.info("="*60)
                self.logger.info(suggestions['llm_suggestions'])
                self.logger.info("="*60)

            return suggestions

        except Exception as e:
            self.logger.error(f"Feedback analysis error: {str(e)}")
            return {'action': 'stop', 'reasoning': f"Error in feedback analysis: {str(e)}"}

    def _execute_prediction(self, config: Dict[str, Any], state: WorkflowState) -> Dict[str, Any]:
        """Execute prediction generation stage"""
        self.logger.info("\n[Stage 7] Prediction Generation")
        state.log("正在生成预测")

        try:
            output_spec = config['output_spec']
            model_artifact = state.models['trained']
            df = state.data['final']
            target_col = config['dataset_spec'].get('target_column', 'label')

            # Generate predictions
            X = df.drop(columns=[target_col])
            predictions_df = self.predictor.generate_prediction(model_artifact, X)

            # Format and save output
            output_path = self.predictor.format_output(
                predictions_df,
                state.data['merged'],  # Use original data for context
                output_spec
            )

            # Save model
            model_path = output_spec.get('model_path', './output/model.pkl')
            self.model_trainer.save_model(model_artifact, model_path)

            state.log(f"Predictions saved to {output_path}")
            return {
                'success': True,
                'output_path': output_path,
                'model_path': model_path
            }

        except Exception as e:
            self.logger.error(f"Prediction error: {str(e)}")
            return {'success': False, 'error': str(e)}

    def _apply_adjustments(self, config: Dict[str, Any], suggestions: Dict[str, Any]) -> Dict[str, Any]:
        """Apply suggested adjustments to workflow config"""
        if not suggestions or 'suggestions' not in suggestions:
            return config

        import copy
        config_copy = copy.deepcopy(config)  # Use deepcopy to avoid reference issues
        adjustments = suggestions['suggestions']

        # Apply feature engineering adjustments
        if 'feature_engineering_spec' in adjustments:
            fe_suggestions = adjustments['feature_engineering_spec']

            if 'add_features' in fe_suggestions:
                self.logger.info("尝试根据建议添加更多特征")
                # For now, we don't have a good way to add new features dynamically
                # The features are defined in preferences, which is static
                # Log the suggestion but don't modify
                for feature_suggestion in fe_suggestions['add_features']:
                    self.logger.info(f"  Suggestion: {feature_suggestion.get('suggestion', 'Add features')}")

        # Apply model training adjustments
        if 'model_spec' in adjustments:
            model_suggestions = adjustments['model_spec']

            if 'try_different_model' in model_suggestions:
                self.logger.info("建议: 尝试不同的模型类型")

                # Rotate through different model types
                # Fix: Use 'type' key consistently (this is what train_model expects)
                current_model = config.get('model_spec', {}).get('type', 'lightgbm')
                model_rotation = {
                    'lightgbm': 'xgboost',
                    'xgboost': 'random_forest',
                    'random_forest': 'lightgbm'
                }

                new_model = model_rotation.get(current_model, 'lightgbm')
                self.logger.info(f"  正在将模型从 {current_model} 切换到 {new_model}")

                if 'model_spec' not in config_copy:
                    config_copy['model_spec'] = {}
                config_copy['model_spec']['type'] = new_model  # Fix: Use 'type' instead of 'model_type'

                # Reset model-specific parameters to avoid conflicts
                # Different models have different parameter names and defaults
                if 'params' in config_copy['model_spec']:
                    old_params = config_copy['model_spec']['params']
                    # Keep only common parameters
                    common_params = {}
                    if 'n_estimators' in old_params:
                        common_params['n_estimators'] = old_params['n_estimators']
                    if 'learning_rate' in old_params:
                        common_params['learning_rate'] = old_params['learning_rate']
                    if 'max_depth' in old_params:
                        common_params['max_depth'] = old_params['max_depth']
                    if 'random_state' in old_params:
                        common_params['random_state'] = old_params['random_state']
                    if 'is_unbalance' in old_params and new_model in ['lightgbm', 'xgboost']:
                        common_params['is_unbalance'] = old_params['is_unbalance']

                    config_copy['model_spec']['params'] = common_params
                    self.logger.info(f"  重置模型参数为通用参数: {list(common_params.keys())}")

            if 'tune_hyperparameters' in model_suggestions:
                self.logger.info("调整超参数")

                # Increase model complexity
                # Fix: Use 'params' key consistently (this is what train_model expects)
                if 'model_spec' in config_copy and 'params' in config_copy['model_spec']:
                    params = config_copy['model_spec']['params']

                    # Increase n_estimators
                    if 'n_estimators' in params:
                        old_val = params['n_estimators']
                        params['n_estimators'] = min(int(params['n_estimators'] * 1.5), 500)
                        self.logger.info(f"  n_estimators（估计器数量）: {old_val} -> {params['n_estimators']}")

                    # Adjust learning rate
                    if 'learning_rate' in params:
                        old_val = params['learning_rate']
                        params['learning_rate'] = max(params['learning_rate'] * 0.8, 0.01)
                        self.logger.info(f"  learning_rate（学习率）: {old_val} -> {params['learning_rate']}")

                    # Increase max_depth
                    if 'max_depth' in params:
                        old_val = params['max_depth']
                        params['max_depth'] = min(params['max_depth'] + 1, 10)
                        self.logger.info(f"  max_depth（最大深度）: {old_val} -> {params['max_depth']}")

        # Apply preprocessing adjustments for class imbalance
        if 'preprocessing_spec' in adjustments:
            prep_suggestions = adjustments['preprocessing_spec']

            if 'handle_class_imbalance' in prep_suggestions:
                self.logger.info("添加类不平衡处理")

                # Add class weights to model params
                # Fix: Use 'params' key consistently
                if 'model_spec' in config_copy:
                    if 'params' not in config_copy['model_spec']:
                        config_copy['model_spec']['params'] = {}

                    params = config_copy['model_spec']['params']

                    # Set class_weight or is_unbalance based on model type
                    model_type = config_copy['model_spec'].get('type', 'lightgbm')

                    if model_type in ['lightgbm', 'xgboost']:
                        params['is_unbalance'] = True
                        self.logger.info("  设置 is_unbalance=True")
                    elif model_type == 'random_forest':
                        params['class_weight'] = 'balanced'
                        self.logger.info("  设置 class_weight=\'balanced\'")

        return config_copy

    def _create_success_result(self, state: WorkflowState, pred_result: Dict[str, Any]) -> Dict[str, Any]:
        """Create success result"""
        return {
            'status': 'success',
            'final_metrics': state.metrics.get('evaluation', {}),
            'output_path': pred_result.get('output_path'),
            'model_path': pred_result.get('model_path'),
            'logs': state.logs
        }

    def _create_failure_result(self, state: WorkflowState, reason: str) -> Dict[str, Any]:
        """Create failure result"""
        return {
            'status': 'failed',
            'reason': reason,
            'logs': state.logs
        }

    def _create_partial_result(self, state: WorkflowState, reason: str) -> Dict[str, Any]:
        """Create partial success result"""
        return {
            'status': 'partial',
            'reason': reason,
            'final_metrics': state.metrics.get('evaluation', {}),
            'logs': state.logs
        }
