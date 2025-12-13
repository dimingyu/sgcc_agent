"""FeedbackAnalysisSkill - 反馈分析技能：分析模型性能并建议工作流调整"""
from typing import Dict, Any, Optional, List
import logging


class FeedbackAnalysisSkill:
    """分析模型性能并建议工作流调整的技能"""

    def __init__(self, logger: Optional[logging.Logger] = None, llm_client=None):
        """
        初始化 FeedbackAnalysisSkill

        Args:
            logger: 日志记录器实例
            llm_client: 用于生成建议的 LLM 客户端（可选）
        """
        self.logger = logger or logging.getLogger(__name__)
        self.llm_client = llm_client

    def analyze_metrics(
        self,
        metrics: Dict[str, float],
        thresholds: Dict[str, float]
    ) -> str:
        """
        分析指标是否满足阈值并提供反馈

        Args:
            metrics: 指标值字典
            thresholds: 指标阈值字典

        Returns:
            自然语言反馈字符串

        Example:
            metrics = {'f1_score': 0.75, 'recall': 0.70, 'precision': 0.80}
            thresholds = {'f1_score': 0.85, 'recall': 0.80, 'precision': 0.80}
        """
        self.logger.info("正在分析指标")

        feedback_parts = []
        issues = []
        successes = []

        for metric_name, metric_value in metrics.items():
            threshold = thresholds.get(metric_name)

            if threshold is None:
                continue

            if metric_value >= threshold:
                successes.append(f"{metric_name}: {metric_value:.4f} (>= {threshold})")
            else:
                gap = threshold - metric_value
                issues.append(f"{metric_name}: {metric_value:.4f} (低于阈值 {threshold}，差距: {gap:.4f})")

        if successes:
            feedback_parts.append("✓ 达标的指标：")
            feedback_parts.extend([f"  - {s}" for s in successes])

        if issues:
            feedback_parts.append("\n✗ 未达标的指标：")
            feedback_parts.extend([f"  - {i}" for i in issues])

            # 添加建议
            feedback_parts.append("\n建议：")
            if any('f1_score' in issue or 'recall' in issue for issue in issues):
                feedback_parts.append("  - 考虑调整类权重以提高召回率")
                feedback_parts.append("  - 尝试特征工程创建更具预测性的特征")
                feedback_parts.append("  - 实验不同的模型超参数")

            if any('precision' in issue for issue in issues):
                feedback_parts.append("  - 考虑调整预测阈值")
                feedback_parts.append("  - 检查特征选择以减少噪声")

        else:
            feedback_parts.append("\n✓ 所有指标都达到或超过阈值！")

        feedback = "\n".join(feedback_parts)
        self.logger.info(f"指标分析完成：发现 {len(issues)} 个问题")

        return feedback

    def suggest_adjustments(
        self,
        problem_description: str,
        context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        根据问题描述建议工作流调整

        Args:
            problem_description: 问题描述
            context: 当前工作流上下文，包括：
                - current_metrics: 当前模型性能指标
                - workflow_stage: 当前工作流阶段
                - previous_attempts: 之前的尝试列表及其结果
                - batch_summary: 批量运行的统计摘要（可选）
                - batch_results: 批量运行的详细结果（可选）

        Returns:
            包含建议调整的字典

        示例输出:
            {
                'action': 'adjust_parameters',  # 或 'retry', 'backtrack', 'continue'
                'stage': 'feature_engineering',  # 需要调整的阶段
                'suggestions': {
                    'feature_engineering_spec': {...},
                    'model_spec': {...}
                },
                'reasoning': 'F1 分数较低，建议增加特征'
            }
        """
        self.logger.info(f"正在生成调整建议：{problem_description}")

        current_metrics = context.get('current_metrics', {})
        workflow_stage = context.get('workflow_stage', 'unknown')
        previous_attempts = context.get('previous_attempts', [])
        batch_summary = context.get('batch_summary', {})
        batch_results = context.get('batch_results', [])

        suggestions = {
            'action': 'continue',
            'stage': workflow_stage,
            'suggestions': {},
            'reasoning': ''
        }

        # 分析批量结果，找出最佳模型类型
        best_model_from_batch = None
        if batch_results:
            model_scores = {}
            for result in batch_results:
                model_type = result.get('model_type', 'unknown')
                f1 = result.get('metrics', {}).get('f1_score', 0)
                if model_type not in model_scores or f1 > model_scores[model_type]:
                    model_scores[model_type] = f1
            if model_scores:
                best_model_from_batch = max(model_scores, key=model_scores.get)
                self.logger.info(f"批量运行中最佳模型类型: {best_model_from_batch} (F1={model_scores[best_model_from_batch]:.4f})")

        # 分析历史尝试，检测改进趋势
        improvement_trend = self._analyze_improvement_trend(previous_attempts)

        # 基于规则的建议
        if 'f1_score' in current_metrics:
            f1 = current_metrics['f1_score']

            if f1 < 0.70:
                # 性能严重不足
                suggestions['action'] = 'adjust_parameters'
                suggestions['stage'] = 'model_training'
                suggestions['suggestions'] = {
                    'model_spec': {
                        'try_different_model': True,
                        'tune_hyperparameters': True,
                        'preferred_model': best_model_from_batch,
                        'suggestions': [
                            '切换到不同的模型类型',
                            '增加模型复杂度（更多估计器、更深的树）',
                            '调整学习率'
                        ]
                    },
                    'feature_engineering_spec': {
                        'add_features': [
                            {
                                'type': 'aggregation',
                                'suggestion': '添加更多聚合特征以捕获模式'
                            },
                            {
                                'type': 'interaction',
                                'suggestion': '在重要变量之间创建交互特征'
                            }
                        ]
                    }
                }
                suggestions['reasoning'] = f'F1 分数 ({f1:.4f}) 极低。尝试不同的模型类型并改进特征。'

            elif f1 < 0.85:
                # 性能中等不足
                suggestions['action'] = 'adjust_parameters'
                suggestions['stage'] = 'model_training'
                suggestions['suggestions'] = {
                    'model_spec': {
                        'try_different_model': True,
                        'tune_hyperparameters': True,
                        'preferred_model': best_model_from_batch,
                        'suggestions': [
                            '切换到不同的模型算法',
                            '增加模型复杂度（更多估计器、更深的树）',
                            '调整学习率',
                            '尝试集成方法'
                        ]
                    }
                }
                suggestions['reasoning'] = f'F1 分数 ({f1:.4f}) 低于目标。尝试不同的模型类型并调整参数。'

        # 检查类不平衡问题
        if 'recall' in current_metrics and 'precision' in current_metrics:
            recall = current_metrics['recall']
            precision = current_metrics['precision']

            if abs(recall - precision) > 0.2:
                suggestions['suggestions']['preprocessing_spec'] = {
                    'handle_class_imbalance': True,
                    'methods': ['SMOTE', 'class_weights', 'threshold_adjustment']
                }
                suggestions['reasoning'] += f' 召回率 ({recall:.4f}) 和精确率 ({precision:.4f}) 之间的差距较大，表明存在类不平衡。'

        # 检查是否陷入循环（使用真实的历史数据）
        if len(previous_attempts) >= 2:
            recent_f1_scores = [
                attempt.get('metrics', {}).get('f1_score', 0)
                for attempt in previous_attempts[-3:]
            ]

            if len(recent_f1_scores) >= 2:
                # 检查是否有改进
                max_improvement = max(
                    recent_f1_scores[i] - recent_f1_scores[i-1]
                    for i in range(1, len(recent_f1_scores))
                )

                if max_improvement < 0.005:  # 改进小于0.5%
                    self.logger.warning(f"最近 {len(recent_f1_scores)} 次迭代改进甚微: {recent_f1_scores}")
                    suggestions['reasoning'] += f' 最近几次迭代改进甚微 (最大改进: {max_improvement:.4f})。'

                    # 如果已经尝试过多次且没有显著改进，建议停止
                    if len(previous_attempts) >= 3 and max_improvement < 0.001:
                        suggestions['action'] = 'stop'
                        suggestions['reasoning'] += ' 建议停止优化，使用当前最佳模型。'

        # 添加历史信息到建议中
        if previous_attempts:
            suggestions['history_summary'] = {
                'total_iterations': len(previous_attempts),
                'improvement_trend': improvement_trend,
                'models_tried': list(set(a.get('model_type', 'unknown') for a in previous_attempts))
            }

        # 使用 LLM 获取更复杂的建议（如果可用）
        if self.llm_client:
            try:
                llm_suggestions = self._get_llm_suggestions(problem_description, context)
                if llm_suggestions:
                    suggestions['llm_suggestions'] = llm_suggestions
            except Exception as e:
                self.logger.warning(f"无法获取 LLM 建议: {str(e)}")

        self.logger.info(f"建议的操作: {suggestions['action']}")
        return suggestions

    def _analyze_improvement_trend(self, previous_attempts: List[Dict]) -> str:
        """分析改进趋势"""
        if len(previous_attempts) < 2:
            return 'insufficient_data'

        f1_scores = [a.get('metrics', {}).get('f1_score', 0) for a in previous_attempts]

        if len(f1_scores) < 2:
            return 'insufficient_data'

        # 计算改进
        improvements = [f1_scores[i] - f1_scores[i-1] for i in range(1, len(f1_scores))]

        avg_improvement = sum(improvements) / len(improvements)

        if avg_improvement > 0.02:
            return 'improving_significantly'
        elif avg_improvement > 0.005:
            return 'improving_slowly'
        elif avg_improvement > -0.005:
            return 'stagnant'
        else:
            return 'degrading'

    def _get_llm_suggestions(self, problem_description: str, context: Dict[str, Any]) -> Optional[str]:
        """
        从 LLM 获取建议

        Args:
            problem_description: 问题描述
            context: 工作流上下文

        Returns:
            LLM 生成的建议
        """
        if not self.llm_client:
            return None

        # 构建历史信息
        previous_attempts = context.get('previous_attempts', [])
        batch_results = context.get('batch_results', [])
        batch_summary = context.get('batch_summary', {})

        history_text = ""
        if previous_attempts:
            history_text = "\n\nPrevious Optimization Rounds:\n"
            for i, attempt in enumerate(previous_attempts, 1):
                metrics = attempt.get('metrics', {})
                model_type = attempt.get('model_type', 'unknown')
                history_text += f"  Round {i}: {model_type} - F1={metrics.get('f1_score', 0):.4f}, "
                history_text += f"Recall={metrics.get('recall', 0):.4f}, Precision={metrics.get('precision', 0):.4f}\n"

        batch_text = ""
        if batch_results:
            batch_text = "\n\nCurrent Batch Results (multiple models tried this round):\n"
            for result in batch_results:
                metrics = result.get('metrics', {})
                model_type = result.get('model_type', 'unknown')
                params = result.get('params', {})
                batch_text += f"  - {model_type}: F1={metrics.get('f1_score', 0):.4f}, "
                batch_text += f"Recall={metrics.get('recall', 0):.4f}, Precision={metrics.get('precision', 0):.4f}\n"
                batch_text += f"    Params: n_estimators={params.get('n_estimators', 'N/A')}, "
                batch_text += f"max_depth={params.get('max_depth', 'N/A')}, "
                batch_text += f"learning_rate={params.get('learning_rate', 'N/A')}\n"

        summary_text = ""
        if batch_summary and 'model_performance' in batch_summary:
            summary_text = "\n\nModel Performance Summary:\n"
            for model, perf in batch_summary['model_performance'].items():
                summary_text += f"  - {model}: avg_F1={perf['avg']:.4f}, max_F1={perf['max']:.4f}, runs={perf['count']}\n"

        prompt = f"""You are a data mining expert analyzing a machine learning workflow optimization process.

Problem: {problem_description}

Current Best Metrics: {context.get('current_metrics', {})}
Workflow Stage: {context.get('workflow_stage', 'unknown')}
Total Previous Rounds: {len(previous_attempts)}
{history_text}
{batch_text}
{summary_text}

Based on the batch results and historical performance, please provide 2-3 specific, actionable suggestions:

1. **Model Selection**: Which model algorithm shows the most promise based on the batch results? Should we focus on lightgbm, xgboost, or random_forest?

2. **Hyperparameter Tuning**: Based on the parameter variations tried, what specific parameter adjustments might help? Consider:
   - n_estimators (number of trees)
   - max_depth (tree depth)
   - learning_rate (for gradient boosting models)

3. **Strategy Recommendation**: Given the improvement trend across rounds, should we:
   - Continue optimizing with adjusted parameters
   - Focus on the best-performing model type
   - Consider stopping if improvements have plateaued

Keep your response concise (within 250 words) and focus on actionable next steps."""

        try:
            self.logger.info("正在请求 LLM 提供工作流改进建议...")
            response = self.llm_client.generate(prompt, max_tokens=400)

            # 记录完整响应用于调试，INFO 级别显示预览
            if len(response) <= 200:
                self.logger.info(f"收到 LLM 建议: {response}")
            else:
                self.logger.info(f"收到 LLM 建议（预览）: {response[:150]}...")
                self.logger.debug(f"完整 LLM 建议: {response}")

            return response
        except Exception as e:
            self.logger.warning(f"获取 LLM 建议时出错: {str(e)}")
            return None

    def evaluate_workflow_health(self, workflow_state: Dict[str, Any]) -> Dict[str, Any]:
        """
        评估工作流的整体健康状况

        Args:
            workflow_state: 工作流当前状态

        Returns:
            包含健康评估的字典
        """
        health = {
            'status': 'healthy',
            'warnings': [],
            'errors': [],
            'recommendations': []
        }

        # 检查数据质量
        if 'data_quality' in workflow_state:
            quality = workflow_state['data_quality']
            if quality.get('missing_values_pct', 0) > 0.5:
                health['warnings'].append('缺失值比例过高 (>50%)')
                health['recommendations'].append('检查缺失值处理策略')

        # 检查特征数量
        if 'feature_count' in workflow_state:
            if workflow_state['feature_count'] < 5:
                health['warnings'].append('可用特征数量很少 (<5)')
                health['recommendations'].append('考虑进行特征工程')
            elif workflow_state['feature_count'] > 1000:
                health['warnings'].append('特征维度很高 (>1000)')
                health['recommendations'].append('考虑进行特征选择')

        # 检查模型性能
        if 'metrics' in workflow_state:
            metrics = workflow_state['metrics']
            if metrics.get('f1_score', 0) < 0.5:
                health['status'] = 'critical'
                health['errors'].append('模型性能极低')

        # 设置整体状态
        if health['errors']:
            health['status'] = 'critical'
        elif health['warnings']:
            health['status'] = 'warning'

        return health
