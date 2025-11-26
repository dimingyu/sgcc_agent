"""Configuration management utilities"""
import os
import json
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from dotenv import load_dotenv


class Config:
    """Configuration manager for the agent"""

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration

        Args:
            config_path: Path to configuration file (JSON or YAML)
        """
        # Load environment variables
        load_dotenv()

        self.config_data = {}

        # Load config file if provided
        if config_path:
            self.load_config_file(config_path)

        # Set default values
        self._set_defaults()

    def _set_defaults(self):
        """Set default configuration values"""
        defaults = {
            'ollama': {
                'host': os.getenv('OLLAMA_HOST', 'http://114.212.84.40:57562'),
                'model': os.getenv('OLLAMA_MODEL', 'qwen3-coder:30b'),
                #'model': os.getenv('OLLAMA_MODEL', 'gpt-oss:20b'),
            },
            'paths': {
                'data': os.getenv('DATA_PATH', './data'),
                'output': os.getenv('OUTPUT_PATH', './output'),
                'logs': os.getenv('LOGS_PATH', './logs'),
            },
            'thresholds': {
                'f1_score': float(os.getenv('F1_THRESHOLD', '0.85')),
                'recall': float(os.getenv('RECALL_THRESHOLD', '0.80')),
                'precision': float(os.getenv('PRECISION_THRESHOLD', '0.80')),
            },
            'model': {
                'default_type': 'lightgbm',
                'test_size': 0.2,
                'random_state': 42,
            },
            'workflow': {
                'max_iterations': int(os.getenv('MAX_ITERATIONS', '10')),
            }
        }

        # Merge defaults with loaded config (loaded config takes precedence)
        for key, value in defaults.items():
            if key not in self.config_data:
                self.config_data[key] = value
            elif isinstance(value, dict):
                self.config_data[key] = {**value, **self.config_data.get(key, {})}

    def load_config_file(self, config_path: str):
        """
        Load configuration from file

        Args:
            config_path: Path to configuration file
        """
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with open(path, 'r', encoding='utf-8') as f:
            if path.suffix in ['.yaml', '.yml']:
                self.config_data = yaml.safe_load(f)
            elif path.suffix == '.json':
                self.config_data = json.load(f)
            else:
                raise ValueError(f"Unsupported config file format: {path.suffix}")

    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key (supports dot notation)

        Args:
            key: Configuration key (e.g., 'ollama.host')
            default: Default value if key not found

        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config_data

        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default

        return value

    def set(self, key: str, value: Any):
        """
        Set configuration value by key (supports dot notation)

        Args:
            key: Configuration key (e.g., 'ollama.host')
            value: Value to set
        """
        keys = key.split('.')
        config = self.config_data

        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]

        config[keys[-1]] = value

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert configuration to dictionary

        Returns:
            Configuration dictionary
        """
        return self.config_data.copy()
