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
        # 迭代历史记录
        self.iteration_history = []
        # 批量运行结果
        self.batch_results = []

    def log(self, message: str, level: str = 'info'):
        """Add log entry"""
        self.logs.append({'level': level, 'message': message, 'stage': self.current_stage})

    def record_iteration(self, iteration: int, metrics: dict, model_type: str, params: dict):
        """记录一次迭代的结果"""
        self.iteration_history.append({
            'iteration': iteration,
            'metrics': metrics.copy(),
            'model_type': model_type,
            'params': params.copy() if params else {}
        })

    def record_batch_result(self, run_id: int, metrics: dict, model_type: str, params: dict, model_artifact=None):
        """记录一次批量运行的结果"""
        self.batch_results.append({
            'run_id': run_id,
            'metrics': metrics.copy(),
            'model_type': model_type,
            'params': params.copy() if params else {},
            'model_artifact': model_artifact
        })

    def get_best_batch_result(self, metric_name: str = 'f1_score'):
        """获取批量运行中最佳结果"""
        if not self.batch_results:
            return None
        return max(self.batch_results, key=lambda x: x['metrics'].get(metric_name, 0))

    def get_batch_summary(self):
        """获取批量运行的统计摘要"""
        if not self.batch_results:
            return {}

        metrics_names = set()
        for result in self.batch_results:
            metrics_names.update(result['metrics'].keys())

        summary = {}
        for metric in metrics_names:
            values = [r['metrics'].get(metric, 0) for r in self.batch_results]
            summary[metric] = {
                'min': min(values),
                'max': max(values),
                'avg': sum(values) / len(values),
                'values': values
            }

        # 统计各模型类型的表现
        model_performance = {}
        for result in self.batch_results:
            model_type = result['model_type']
            if model_type not in model_performance:
                model_performance[model_type] = []
            model_performance[model_type].append(result['metrics'].get('f1_score', 0))

        summary['model_performance'] = {
            model: {'avg': sum(scores)/len(scores), 'max': max(scores), 'count': len(scores)}
            for model, scores in model_performance.items()
        }

        return summary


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
        Execute complete data mining workflow with batch training and unified analysis

        Args:
            workflow_config: Complete workflow configuration including:
                - dataset_spec: Data source and table specifications
                - preprocessing_spec: Preprocessing configuration
                - feature_engineering_spec: Feature engineering configuration
                - model_spec: Model training configuration
                - evaluation_spec: Evaluation metrics and thresholds
                - output_spec: Output configuration
                - max_iterations: Maximum number of optimization rounds (default: 3)
                - batch_runs_per_iteration: Number of ML runs per batch (default: 5)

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
        self.logger.info("开始执行数据挖掘工作流（批量训练模式）")
        self.logger.info("=" * 80)

        # Initialize workflow state
        state = WorkflowState()
        max_iterations = workflow_config.get('max_iterations', 3)
        batch_runs = workflow_config.get('batch_runs_per_iteration', 5)  # 每批次运行次数
        current_iteration = 0

        self.logger.info(f"配置: 最大迭代轮数={max_iterations}, 每轮批量运行={batch_runs}次")

        try:
            # Stage 1: Data Loading (只执行一次)
            state.current_stage = 'data_loading'
            data_result = self._execute_data_loading(workflow_config, state)
            if not data_result['success']:
                return self._create_failure_result(state, "Data loading failed")

            # Stage 2: Data Preprocessing (只执行一次)
            state.current_stage = 'preprocessing'
            preprocess_result = self._execute_preprocessing(workflow_config, state)
            if not preprocess_result['success']:
                return self._create_failure_result(state, "Preprocessing failed")

            # Stage 3: Feature Engineering (只执行一次)
            state.current_stage = 'feature_engineering'
            feature_result = self._execute_feature_engineering(workflow_config, state)
            if not feature_result['success']:
                return self._create_failure_result(state, "Feature engineering failed")

        except Exception as e:
            self.logger.error(f"数据准备阶段出错: {str(e)}", exc_info=True)
            return self._create_failure_result(state, f"Data preparation failed: {str(e)}")

        # Main optimization loop
        while current_iteration < max_iterations:
            current_iteration += 1
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"第 {current_iteration}/{max_iterations} 轮优化")
            self.logger.info(f"{'='*60}")

            # 清空本轮批量结果
            state.batch_results = []

            try:
                # Stage 4: 批量模型训练
                state.current_stage = 'batch_model_training'
                batch_result = self._execute_batch_training(workflow_config, state, batch_runs, current_iteration)

                if not batch_result['success']:
                    self.logger.error("批量训练失败")
                    continue

                # Stage 5: 统一分析所有结果
                state.current_stage = 'unified_feedback_analysis'
                eval_spec = workflow_config.get('evaluation_spec', {})
                thresholds = eval_spec.get('thresholds', {})

                feedback_result = self._execute_unified_feedback_analysis(
                    workflow_config, state, thresholds
                )

                # 检查是否达标
                if feedback_result['action'] == 'continue':
                    # 成功！使用最佳模型生成预测
                    self.logger.info("✓ 找到满足阈值的模型，生成预测结果")
                    state.current_stage = 'prediction'

                    # 使用最佳模型
                    best_result = state.get_best_batch_result()
                    if best_result and best_result.get('model_artifact'):
                        state.models['trained'] = best_result['model_artifact']
                        state.metrics['evaluation'] = best_result['metrics']

                    pred_result = self._execute_prediction(workflow_config, state)
                    return self._create_success_result(state, pred_result)

                elif feedback_result['action'] == 'stop':
                    self.logger.warning("反馈分析建议停止优化")
                    # 使用最佳模型生成预测
                    best_result = state.get_best_batch_result()
                    if best_result and best_result.get('model_artifact'):
                        state.models['trained'] = best_result['model_artifact']
                        state.metrics['evaluation'] = best_result['metrics']
                        state.current_stage = 'prediction'
                        pred_result = self._execute_prediction(workflow_config, state)
                        return self._create_partial_result_with_output(
                            state, feedback_result['reasoning'], pred_result
                        )
                    return self._create_partial_result(state, feedback_result['reasoning'])

                elif feedback_result['action'] == 'adjust_parameters':
                    # 应用调整，进入下一轮
                    self.logger.info("根据分析结果调整参数，进入下一轮优化")
                    workflow_config = self._apply_adjustments(workflow_config, feedback_result)

                    # 记录本轮迭代历史
                    best_result = state.get_best_batch_result()
                    if best_result:
                        state.record_iteration(
                            iteration=current_iteration,
                            metrics=best_result['metrics'],
                            model_type=best_result['model_type'],
                            params=best_result['params']
                        )

            except Exception as e:
                self.logger.error(f"第 {current_iteration} 轮优化出错: {str(e)}", exc_info=True)
                state.log(f"错误: {str(e)}", level='error')

        # 达到最大迭代次数，使用最佳模型生成结果
        self.logger.warning(f"已达到最大迭代轮数 ({max_iterations})")
        best_result = state.get_best_batch_result()
        if best_result and best_result.get('model_artifact'):
            state.models['trained'] = best_result['model_artifact']
            state.metrics['evaluation'] = best_result['metrics']
            state.current_stage = 'prediction'
            pred_result = self._execute_prediction(workflow_config, state)
            return self._create_partial_result_with_output(
                state, "已达到最大迭代轮数，使用最佳模型生成结果", pred_result
            )

        return self._create_partial_result(state, "已达到最大迭代轮数但未找到有效模型")

    def _execute_batch_training(
        self,
        config: Dict[str, Any],
        state: WorkflowState,
        batch_runs: int,
        iteration: int
    ) -> Dict[str, Any]:
        """执行批量模型训练"""
        self.logger.info(f"\n[批量训练] 开始执行 {batch_runs} 次模型训练")

        model_spec = config['model_spec']
        df = state.data['final']
        target_col = config['dataset_spec'].get('target_column', 'label')

        if target_col not in df.columns:
            return {'success': False, 'error': f"Target column '{target_col}' not found"}

        X = df.drop(columns=[target_col])
        y = df[target_col]

        # 定义要尝试的模型配置
        model_configs = self._generate_model_configs(model_spec, batch_runs, state.iteration_history)

        for run_id, model_config in enumerate(model_configs, 1):
            model_type = model_config['type']
            params = model_config['params']

            self.logger.info(f"\n  运行 {run_id}/{batch_runs}: {model_type}")
            self.logger.info(f"  参数: {params}")

            try:
                # 训练模型
                model_artifact = self.model_trainer.train_model(X, y, model_type, params)

                metrics = model_artifact.metrics
                self.logger.info(f"  结果: F1={metrics.get('f1_score', 0):.4f}, "
                               f"Recall={metrics.get('recall', 0):.4f}, "
                               f"Precision={metrics.get('precision', 0):.4f}")

                # 记录批量结果
                state.record_batch_result(
                    run_id=run_id,
                    metrics=metrics,
                    model_type=model_type,
                    params=params,
                    model_artifact=model_artifact
                )

            except Exception as e:
                self.logger.warning(f"  运行 {run_id} 失败: {str(e)}")
                state.log(f"批量训练运行 {run_id} 失败: {str(e)}", level='warning')

        # 打印批量训练摘要
        summary = state.get_batch_summary()
        if summary:
            self.logger.info(f"\n[批量训练摘要]")
            if 'f1_score' in summary:
                f1_stats = summary['f1_score']
                self.logger.info(f"  F1 Score: min={f1_stats['min']:.4f}, "
                               f"max={f1_stats['max']:.4f}, avg={f1_stats['avg']:.4f}")
            if 'model_performance' in summary:
                self.logger.info(f"  各模型表现:")
                for model, perf in summary['model_performance'].items():
                    self.logger.info(f"    {model}: avg={perf['avg']:.4f}, "
                                   f"max={perf['max']:.4f}, runs={perf['count']}")

        return {'success': len(state.batch_results) > 0}

    def _generate_model_configs(
        self,
        base_spec: Dict[str, Any],
        num_configs: int,
        iteration_history: list
    ) -> list:
        """生成多样化的模型配置，确保每次运行使用不同参数"""
        configs = []

        base_type = base_spec.get('type', 'lightgbm')
        base_params = base_spec.get('params', {})

        # 模型类型列表
        model_types = ['lightgbm', 'xgboost', 'random_forest']

        # 分析历史表现，找出最佳模型类型
        best_model_type = base_type
        if iteration_history:
            model_scores = {}
            for hist in iteration_history:
                mt = hist.get('model_type', base_type)
                score = hist.get('metrics', {}).get('f1_score', 0)
                if mt not in model_scores or score > model_scores[mt]:
                    model_scores[mt] = score
            if model_scores:
                best_model_type = max(model_scores, key=model_scores.get)
                self.logger.info(f"根据历史记录，最佳模型类型: {best_model_type}")

        # 预定义的参数组合，确保多样性
        param_variants = [
            # 变体1: 基础配置
            {'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.1},
            # 变体2: 更多树，较浅
            {'n_estimators': 200, 'max_depth': 4, 'learning_rate': 0.05},
            # 变体3: 较少树，较深
            {'n_estimators': 50, 'max_depth': 10, 'learning_rate': 0.15},
            # 变体4: 中等配置
            {'n_estimators': 150, 'max_depth': 8, 'learning_rate': 0.08},
            # 变体5: 高复杂度
            {'n_estimators': 300, 'max_depth': 5, 'learning_rate': 0.03},
            # 变体6: 快速学习
            {'n_estimators': 80, 'max_depth': 7, 'learning_rate': 0.2},
            # 变体7: 保守配置
            {'n_estimators': 120, 'max_depth': 5, 'learning_rate': 0.1},
            # 变体8: 激进配置
            {'n_estimators': 250, 'max_depth': 12, 'learning_rate': 0.05},
        ]

        # 根据迭代轮数调整起始索引，确保每轮尝试不同组合
        iteration_offset = len(iteration_history) * num_configs

        for i in range(num_configs):
            if i == 0:
                # 第一个配置：使用用户指定的基础配置
                configs.append({
                    'type': base_type,
                    'params': base_params.copy()
                })
            elif i == 1:
                # 第二个配置：尝试历史最佳或不同模型类型
                alt_type = best_model_type if best_model_type != base_type else model_types[(model_types.index(base_type) + 1) % 3]
                configs.append({
                    'type': alt_type,
                    'params': self._get_default_params(alt_type)
                })
            elif i == 2:
                # 第三个配置：尝试第三种模型
                tried_types = {configs[0]['type'], configs[1]['type']}
                remaining = [t for t in model_types if t not in tried_types]
                third_type = remaining[0] if remaining else model_types[0]
                configs.append({
                    'type': third_type,
                    'params': self._get_default_params(third_type)
                })
            else:
                # 后续配置：使用预定义变体，轮换模型类型
                variant_idx = (iteration_offset + i) % len(param_variants)
                model_idx = i % len(model_types)
                model_type = model_types[model_idx]

                params = self._get_default_params(model_type)
                variant = param_variants[variant_idx]

                # 应用变体参数
                params['n_estimators'] = variant['n_estimators']
                params['max_depth'] = variant['max_depth']
                if 'learning_rate' in params:
                    params['learning_rate'] = variant['learning_rate']
                params['random_state'] = 42 + iteration_offset + i

                configs.append({
                    'type': model_type,
                    'params': params
                })

        # 打印生成的配置摘要
        self.logger.info(f"生成 {len(configs)} 个模型配置:")
        for idx, cfg in enumerate(configs, 1):
            self.logger.info(f"  配置{idx}: {cfg['type']} - n_est={cfg['params'].get('n_estimators', 'N/A')}, "
                           f"depth={cfg['params'].get('max_depth', 'N/A')}, lr={cfg['params'].get('learning_rate', 'N/A')}")

        return configs

    def _get_default_params(self, model_type: str) -> dict:
        """获取模型类型的默认参数"""
        defaults = {
            'lightgbm': {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': 6,
                'random_state': 42,
                'is_unbalance': True
            },
            'xgboost': {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': 6,
                'random_state': 42
            },
            'random_forest': {
                'n_estimators': 100,
                'max_depth': 10,
                'random_state': 42,
                'class_weight': 'balanced'
            }
        }
        return defaults.get(model_type, {}).copy()

    def _execute_unified_feedback_analysis(
        self,
        config: Dict[str, Any],
        state: WorkflowState,
        thresholds: Dict[str, float]
    ) -> Dict[str, Any]:
        """统一分析所有批量运行结果"""
        self.logger.info("\n[统一反馈分析] 分析所有运行结果")

        if not state.batch_results:
            return {'action': 'stop', 'reasoning': '没有成功的训练结果'}

        # 获取最佳结果
        best_result = state.get_best_batch_result()
        best_metrics = best_result['metrics']

        # 获取统计摘要
        summary = state.get_batch_summary()

        # 打印分析
        self.logger.info(f"\n最佳模型: {best_result['model_type']}")
        self.logger.info(f"最佳指标: {best_metrics}")

        # 分析指标
        feedback = self.feedback_analyzer.analyze_metrics(best_metrics, thresholds)
        self.logger.info(f"\n{feedback}")

        # 检查是否满足阈值
        meets_thresholds = all(
            best_metrics.get(metric, 0) >= threshold
            for metric, threshold in thresholds.items()
        )

        if meets_thresholds:
            return {'action': 'continue', 'reasoning': '所有指标满足阈值'}

        # 构建完整的历史上下文
        context = {
            'current_metrics': best_metrics,
            'workflow_stage': state.current_stage,
            'previous_attempts': state.iteration_history,
            'batch_summary': summary,
            'batch_results': [
                {
                    'run_id': r['run_id'],
                    'model_type': r['model_type'],
                    'metrics': r['metrics'],
                    'params': r['params']
                }
                for r in state.batch_results
            ]
        }

        # 获取调整建议
        problem_desc = f"批量运行完成，最佳 F1={best_metrics.get('f1_score', 0):.4f}，未达到阈值"
        suggestions = self.feedback_analyzer.suggest_adjustments(problem_desc, context)

        # 记录 LLM 建议
        if 'llm_suggestions' in suggestions and suggestions['llm_suggestions']:
            self.logger.info("\n" + "="*60)
            self.logger.info("LLM 专家建议：")
            self.logger.info("="*60)
            self.logger.info(suggestions['llm_suggestions'])
            self.logger.info("="*60)

        return suggestions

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

                # Get encoding config from preferences (LLM-generated)
                encoding_config = preprocess_spec.get('encoding', {'column_encodings': {}})

                # Check if encoding config has column_encodings
                if 'column_encodings' not in encoding_config:
                    encoding_config['column_encodings'] = {}

                # Log LLM-generated encoding config
                llm_encodings = encoding_config.get('column_encodings', {})
                if llm_encodings:
                    self.logger.info(f"使用 LLM 生成的编码配置:")
                    for col, enc_config in llm_encodings.items():
                        method = enc_config.get('method', 'label')
                        if method == 'ordinal' and 'order' in enc_config:
                            self.logger.info(f"  {col}: ordinal, order={enc_config['order']}")
                        else:
                            self.logger.info(f"  {col}: {method}")

                # Add fallback for columns not in LLM config (use label encoding)
                for col in non_id_categorical:
                    if col not in encoding_config['column_encodings']:
                        encoding_config['column_encodings'][col] = {'method': 'label'}
                        self.logger.info(f"  {col}: label (自动添加)")

                # Apply encoding
                if non_id_categorical:
                    df = self.preprocessor.encode_features(df, encoding_config)

            elif 'encoding' in preprocess_spec:
                # Use explicit encoding config if provided
                df = self.preprocessor.encode_features(df, preprocess_spec['encoding'])

            # Normalize features
            if 'normalization' in preprocess_spec:
                df = self.preprocessor.normalize_features(df, preprocess_spec['normalization'])

            # Encode target column if it's categorical (e.g., 'yes'/'no' -> 1/0)
            if target_column and target_column in df.columns:
                if df[target_column].dtype == 'object':
                    from sklearn.preprocessing import LabelEncoder
                    le = LabelEncoder()
                    df[target_column] = le.fit_transform(df[target_column])
                    # Store the mapping for reference (e.g., {'no': 0, 'yes': 1})
                    label_mapping = dict(zip(le.classes_, le.transform(le.classes_)))
                    self.logger.info(f"目标列 '{target_column}' 已编码: {label_mapping}")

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

    def _create_partial_result_with_output(
        self,
        state: WorkflowState,
        reason: str,
        pred_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Create partial success result with output files"""
        return {
            'status': 'partial',
            'reason': reason,
            'final_metrics': state.metrics.get('evaluation', {}),
            'output_path': pred_result.get('output_path'),
            'model_path': pred_result.get('model_path'),
            'logs': state.logs
        }
