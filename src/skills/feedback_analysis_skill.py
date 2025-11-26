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

        suggestions = {
            'action': 'continue',
            'stage': workflow_stage,
            'suggestions': {},
            'reasoning': ''
        }

        # 基于规则的建议
        if 'f1_score' in current_metrics:
            f1 = current_metrics['f1_score']

            if f1 < 0.70:
                # 性能严重不足 - 优先尝试不同模型类型
                suggestions['action'] = 'adjust_parameters'
                suggestions['stage'] = 'model_training'
                suggestions['suggestions'] = {
                    'model_spec': {
                        'try_different_model': True,  # 优先尝试不同模型
                        'tune_hyperparameters': True,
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
                # 性能中等不足 - 尝试不同模型
                suggestions['action'] = 'adjust_parameters'
                suggestions['stage'] = 'model_training'
                suggestions['suggestions'] = {
                    'model_spec': {
                        'try_different_model': True,  # 关键改变：尝试不同模型
                        'tune_hyperparameters': True,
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

        # 检查是否陷入循环
        if len(previous_attempts) > 3:
            recent_f1_scores = [attempt.get('metrics', {}).get('f1_score', 0) for attempt in previous_attempts[-3:]]
            if all(abs(recent_f1_scores[i] - recent_f1_scores[i-1]) < 0.01 for i in range(1, len(recent_f1_scores))):
                suggestions['action'] = 'stop'
                suggestions['reasoning'] += ' 最近几次尝试没有显著改善。建议人工介入。'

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

        prompt = f"""You are a data mining expert analyzing a machine learning workflow.

Problem: {problem_description}

Current Context:
- Metrics: {context.get('current_metrics', {})}
- Workflow Stage: {context.get('workflow_stage', 'unknown')}
- Number of Previous Attempts: {len(context.get('previous_attempts', []))}

Please provide 2-3 specific, actionable suggestions to improve model performance.
Focus on:
1. Which model algorithm might work better (lightgbm, xgboost, random_forest)
2. Which hyperparameters should be adjusted
3. Whether to try different feature engineering approaches

Keep your response concise (within 200 words)."""

        try:
            self.logger.info("正在请求 LLM 提供工作流改进建议...")
            response = self.llm_client.generate(prompt, max_tokens=300)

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
