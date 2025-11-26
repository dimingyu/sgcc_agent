"""Short-term memory for current task context"""
from typing import Dict, Any, List, Optional
from datetime import datetime
import json


class ShortTermMemory:
    """
    Short-term memory for storing current task context, workflow progress,
    intermediate results, and decision history
    """

    def __init__(self):
        """Initialize short-term memory"""
        self.context = {}
        self.workflow_progress = {}
        self.intermediate_results = {}
        self.decision_history = []
        self.created_at = datetime.now()

    def set_context(self, key: str, value: Any):
        """
        Set context value

        Args:
            key: Context key
            value: Context value
        """
        self.context[key] = value

    def get_context(self, key: str, default: Any = None) -> Any:
        """
        Get context value

        Args:
            key: Context key
            default: Default value if key not found

        Returns:
            Context value
        """
        return self.context.get(key, default)

    def update_progress(self, stage: str, status: str, details: Optional[Dict[str, Any]] = None):
        """
        Update workflow progress

        Args:
            stage: Workflow stage name
            status: Status (started, in_progress, completed, failed)
            details: Additional details
        """
        self.workflow_progress[stage] = {
            'status': status,
            'timestamp': datetime.now().isoformat(),
            'details': details or {}
        }

    def get_progress(self, stage: Optional[str] = None) -> Dict[str, Any]:
        """
        Get workflow progress

        Args:
            stage: Specific stage to get progress for (None for all)

        Returns:
            Progress information
        """
        if stage:
            return self.workflow_progress.get(stage, {})
        return self.workflow_progress

    def store_result(self, key: str, result: Any):
        """
        Store intermediate result

        Args:
            key: Result key
            result: Result value
        """
        self.intermediate_results[key] = result

    def get_result(self, key: str, default: Any = None) -> Any:
        """
        Get intermediate result

        Args:
            key: Result key
            default: Default value if key not found

        Returns:
            Result value
        """
        return self.intermediate_results.get(key, default)

    def record_decision(self, decision: str, reasoning: str, metadata: Optional[Dict[str, Any]] = None):
        """
        Record agent decision

        Args:
            decision: Decision made
            reasoning: Reasoning behind the decision
            metadata: Additional metadata
        """
        self.decision_history.append({
            'decision': decision,
            'reasoning': reasoning,
            'timestamp': datetime.now().isoformat(),
            'metadata': metadata or {}
        })

    def get_decision_history(self) -> List[Dict[str, Any]]:
        """
        Get decision history

        Returns:
            List of decisions
        """
        return self.decision_history

    def clear(self):
        """Clear all memory"""
        self.context.clear()
        self.workflow_progress.clear()
        self.intermediate_results.clear()
        self.decision_history.clear()

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert memory to dictionary

        Returns:
            Dictionary representation
        """
        return {
            'context': self.context,
            'workflow_progress': self.workflow_progress,
            'intermediate_results': self.intermediate_results,
            'decision_history': self.decision_history,
            'created_at': self.created_at.isoformat()
        }

    def from_dict(self, data: Dict[str, Any]):
        """
        Load memory from dictionary

        Args:
            data: Dictionary with memory data
        """
        self.context = data.get('context', {})
        self.workflow_progress = data.get('workflow_progress', {})
        self.intermediate_results = data.get('intermediate_results', {})
        self.decision_history = data.get('decision_history', [])
