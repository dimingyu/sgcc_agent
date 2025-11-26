"""DataMiningAgent - Main agent for data mining tasks"""
from typing import Dict, Any, Optional
import logging

try:
    from ..skills.data_mining_workflow_skill import DataMiningWorkflowSkill
    from ..planner.data_mining_planner import DataMiningPlanner
    from ..memory.short_term_memory import ShortTermMemory
    from ..utils.logger import setup_logger
    from ..utils.config import Config
    from ..utils.llm_client import SimpleLLMClient
except ImportError:
    # Fallback for direct execution
    from skills.data_mining_workflow_skill import DataMiningWorkflowSkill
    from planner.data_mining_planner import DataMiningPlanner
    from memory.short_term_memory import ShortTermMemory
    from utils.logger import setup_logger
    from utils.config import Config
    from utils.llm_client import SimpleLLMClient


class DataMiningAgent:
    """
    Main LLM Agent for automating data mining tasks.

    This agent:
    1. Receives high-level task requests
    2. Uses the Planner to create workflow configurations
    3. Executes workflows using DataMiningWorkflowSkill
    4. Monitors progress and makes decisions based on feedback
    5. Maintains context in memory
    """

    def __init__(
        self,
        config: Optional[Config] = None,
        logger: Optional[logging.Logger] = None,
        llm_client=None,
        enable_llm_suggestions: bool = True
    ):
        """
        Initialize DataMiningAgent

        Args:
            config: Configuration instance
            logger: Logger instance
            llm_client: LLM client for advanced reasoning (optional)
            enable_llm_suggestions: Whether to enable LLM-based suggestions (default: True)
        """
        self.config = config or Config()
        self.logger = logger or setup_logger('DataMiningAgent')

        # Initialize LLM client if not provided and enabled
        if llm_client is None and enable_llm_suggestions:
            try:
                self.llm_client = SimpleLLMClient(config=self.config, logger=self.logger)
                self.logger.info("LLM client initialized for intelligent suggestions")
            except Exception as e:
                self.logger.warning(f"Failed to initialize LLM client: {e}")
                self.llm_client = None
        else:
            self.llm_client = llm_client

        # Initialize components
        self.planner = DataMiningPlanner(logger=self.logger)
        self.workflow_skill = DataMiningWorkflowSkill(logger=self.logger, llm_client=self.llm_client)
        self.memory = ShortTermMemory()

        self.logger.info("DataMiningAgent initialized")

    def execute_task(
        self,
        task_description: str,
        data_info: Dict[str, Any],
        preferences: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Execute a data mining task from natural language description

        Args:
            task_description: Natural language task description
                Example: "预测下月电费逾期用户"
            data_info: Information about the dataset
                Example: {
                    'data_path': './data/feerisk',
                    'table_specs': [...],
                    'target_column': 'is_overdue'
                }
            preferences: User preferences (optional)
                Example: {
                    'model_type': 'lightgbm',
                    'f1_threshold': 0.85
                }

        Returns:
            Dictionary with execution results
        """
        self.logger.info("=" * 80)
        self.logger.info(f"New Task: {task_description}")
        self.logger.info("=" * 80)

        # Store task in memory
        self.memory.set_context('task_description', task_description)
        self.memory.set_context('data_info', data_info)
        self.memory.set_context('preferences', preferences or {})

        try:
            # Stage 1: Plan workflow
            self.logger.info("\n[Agent] Stage 1: Planning workflow")
            self.memory.update_progress('planning', 'started')

            workflow_config = self.planner.create_workflow_config(
                task_description,
                data_info,
                preferences
            )

            # Validate configuration
            is_valid, errors = self.planner.validate_config(workflow_config)
            if not is_valid:
                self.logger.error(f"Invalid workflow configuration: {errors}")
                return {
                    'status': 'failed',
                    'reason': 'Invalid configuration',
                    'errors': errors
                }

            self.memory.store_result('workflow_config', workflow_config)
            self.memory.update_progress('planning', 'completed')
            self.memory.record_decision(
                'workflow_created',
                'Successfully created workflow configuration',
                {'config_sections': list(workflow_config.keys())}
            )

            # Stage 2: Execute workflow
            self.logger.info("\n[Agent] Stage 2: Executing workflow")
            self.memory.update_progress('execution', 'started')

            result = self.workflow_skill.execute_workflow(workflow_config)

            self.memory.store_result('execution_result', result)
            self.memory.update_progress('execution', 'completed', {'status': result['status']})

            # Stage 3: Generate report
            self.logger.info("\n[Agent] Stage 3: Generating report")
            report = self._generate_report(task_description, result)

            self.logger.info("\n" + "=" * 80)
            self.logger.info("Task Execution Complete")
            self.logger.info("=" * 80)

            return {
                'status': result['status'],
                'task_description': task_description,
                'result': result,
                'report': report,
                'memory': self.memory.to_dict()
            }

        except Exception as e:
            self.logger.error(f"Error executing task: {str(e)}", exc_info=True)
            self.memory.update_progress('execution', 'failed', {'error': str(e)})

            return {
                'status': 'failed',
                'reason': str(e),
                'task_description': task_description,
                'memory': self.memory.to_dict()
            }

    def _generate_report(self, task_description: str, result: Dict[str, Any]) -> str:
        """
        Generate final task report

        Args:
            task_description: Task description
            result: Execution result

        Returns:
            Report string
        """
        report_lines = []

        report_lines.append("=" * 80)
        report_lines.append("DATA MINING TASK REPORT")
        report_lines.append("=" * 80)
        report_lines.append(f"\nTask: {task_description}")
        report_lines.append(f"\nStatus: {result['status'].upper()}")

        if result['status'] == 'success':
            report_lines.append("\n✓ Task completed successfully!")

            if 'final_metrics' in result:
                report_lines.append("\nModel Performance Metrics:")
                for metric, value in result['final_metrics'].items():
                    report_lines.append(f"  - {metric}: {value:.4f}")

            if 'output_path' in result:
                report_lines.append(f"\nPredictions saved to: {result['output_path']}")

            if 'model_path' in result:
                report_lines.append(f"Model saved to: {result['model_path']}")

        elif result['status'] == 'partial':
            report_lines.append(f"\n⚠ Task partially completed: {result.get('reason', 'Unknown')}")

            if 'final_metrics' in result:
                report_lines.append("\nBest Metrics Achieved:")
                for metric, value in result['final_metrics'].items():
                    report_lines.append(f"  - {metric}: {value:.4f}")

        else:  # failed
            report_lines.append(f"\n✗ Task failed: {result.get('reason', 'Unknown error')}")

        # Add execution summary
        if 'logs' in result:
            report_lines.append(f"\nExecution Steps: {len(result['logs'])}")

        report_lines.append("\n" + "=" * 80)

        return "\n".join(report_lines)

    def get_memory(self) -> Dict[str, Any]:
        """
        Get current memory state

        Returns:
            Memory dictionary
        """
        return self.memory.to_dict()

    def clear_memory(self):
        """Clear agent memory"""
        self.memory.clear()
        self.logger.info("Agent memory cleared")

    def get_workflow_status(self) -> Dict[str, Any]:
        """
        Get current workflow status

        Returns:
            Workflow status dictionary
        """
        return {
            'progress': self.memory.get_progress(),
            'decisions': self.memory.get_decision_history()
        }
