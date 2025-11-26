"""ModelTrainingSkill - Skill for training and evaluating machine learning models"""
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List
import logging
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC


class ModelArtifact:
    """Container for trained model and metadata"""

    def __init__(self, model, model_type: str, params: Dict[str, Any], metrics: Dict[str, float] = None):
        """
        Initialize ModelArtifact

        Args:
            model: Trained model object
            model_type: Type of the model
            params: Model parameters
            metrics: Training/validation metrics
        """
        self.model = model
        self.model_type = model_type
        self.params = params
        self.metrics = metrics or {}
        self.feature_names = None
        self.feature_importances = None

    def save(self, path: str):
        """Save model artifact to file"""
        joblib.dump(self, path)

    @staticmethod
    def load(path: str):
        """Load model artifact from file"""
        return joblib.load(path)


class ModelTrainingSkill:
    """Skill for training and evaluating machine learning models"""

    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        Initialize ModelTrainingSkill

        Args:
            logger: Logger instance
        """
        self.logger = logger or logging.getLogger(__name__)
        self.supported_models = {
            'lightgbm': self._train_lightgbm,
            'xgboost': self._train_xgboost,
            'random_forest': self._train_random_forest,
            'logistic_regression': self._train_logistic_regression,
            'gradient_boosting': self._train_gradient_boosting,
            'svm': self._train_svm,
        }

    def train_model(
        self,
        features_df: pd.DataFrame,
        labels_df: pd.DataFrame,
        model_type: str,
        params: Dict[str, Any]
    ) -> ModelArtifact:
        """
        Train a machine learning model

        Args:
            features_df: DataFrame with features
            labels_df: DataFrame or Series with labels
            model_type: Type of model to train
            params: Model parameters including:
                - model_params: Model-specific hyperparameters
                - test_size: Test set size (default: 0.2)
                - random_state: Random state for reproducibility
                - validation_split: Whether to create validation set

        Returns:
            ModelArtifact containing trained model and metadata

        Example:
            params = {
                'model_params': {
                    'n_estimators': 100,
                    'learning_rate': 0.1,
                    'max_depth': 7
                },
                'test_size': 0.2,
                'random_state': 42
            }
        """
        self.logger.info(f"Training {model_type} model")

        # Validate model type
        if model_type not in self.supported_models:
            raise ValueError(f"Unsupported model type: {model_type}. Supported: {list(self.supported_models.keys())}")

        # Prepare data
        X = features_df.values if isinstance(features_df, pd.DataFrame) else features_df
        y = labels_df.values.ravel() if isinstance(labels_df, pd.DataFrame) else labels_df.ravel()

        # Split data
        test_size = params.get('test_size', 0.2)
        random_state = params.get('random_state', 42)

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        self.logger.info(f"Training set: {len(X_train)} samples, Validation set: {len(X_val)} samples")

        # Get model-specific parameters
        model_params = params.get('model_params', {})

        # Train model
        train_func = self.supported_models[model_type]
        model = train_func(X_train, y_train, model_params)

        # Evaluate on validation set
        val_metrics = self._evaluate(model, X_val, y_val)

        # Create model artifact
        artifact = ModelArtifact(
            model=model,
            model_type=model_type,
            params=model_params,
            metrics=val_metrics
        )

        # Store feature names if available
        if isinstance(features_df, pd.DataFrame):
            artifact.feature_names = features_df.columns.tolist()

        # Get feature importances if available
        if hasattr(model, 'feature_importances_'):
            artifact.feature_importances = model.feature_importances_

        self.logger.info(f"Model training completed. Validation metrics: {val_metrics}")
        return artifact

    def _train_lightgbm(self, X_train, y_train, params: Dict[str, Any]):
        """Train LightGBM model"""
        default_params = {
            'objective': 'binary',
            'metric': 'binary_logloss',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.9,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1
        }
        default_params.update(params)

        n_estimators = default_params.pop('n_estimators', 100)

        model = lgb.LGBMClassifier(n_estimators=n_estimators, **default_params)
        model.fit(X_train, y_train)

        self.logger.info("LightGBM model trained")
        return model

    def _train_xgboost(self, X_train, y_train, params: Dict[str, Any]):
        """Train XGBoost model"""
        default_params = {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42
        }
        default_params.update(params)

        n_estimators = default_params.pop('n_estimators', 100)

        model = xgb.XGBClassifier(n_estimators=n_estimators, **default_params)
        model.fit(X_train, y_train)

        self.logger.info("XGBoost model trained")
        return model

    def _train_random_forest(self, X_train, y_train, params: Dict[str, Any]):
        """Train Random Forest model"""
        default_params = {
            'n_estimators': 100,
            'max_depth': None,
            'min_samples_split': 2,
            'min_samples_leaf': 1,
            'random_state': 42,
            'n_jobs': -1
        }
        default_params.update(params)

        model = RandomForestClassifier(**default_params)
        model.fit(X_train, y_train)

        self.logger.info("Random Forest model trained")
        return model

    def _train_logistic_regression(self, X_train, y_train, params: Dict[str, Any]):
        """Train Logistic Regression model"""
        default_params = {
            'max_iter': 1000,
            'random_state': 42,
            'n_jobs': -1
        }
        default_params.update(params)

        model = LogisticRegression(**default_params)
        model.fit(X_train, y_train)

        self.logger.info("Logistic Regression model trained")
        return model

    def _train_gradient_boosting(self, X_train, y_train, params: Dict[str, Any]):
        """Train Gradient Boosting model"""
        default_params = {
            'n_estimators': 100,
            'learning_rate': 0.1,
            'max_depth': 3,
            'random_state': 42
        }
        default_params.update(params)

        model = GradientBoostingClassifier(**default_params)
        model.fit(X_train, y_train)

        self.logger.info("Gradient Boosting model trained")
        return model

    def _train_svm(self, X_train, y_train, params: Dict[str, Any]):
        """Train SVM model"""
        default_params = {
            'kernel': 'rbf',
            'random_state': 42,
            'probability': True
        }
        default_params.update(params)

        model = SVC(**default_params)
        model.fit(X_train, y_train)

        self.logger.info("SVM model trained")
        return model

    def _evaluate(self, model, X_val, y_val) -> Dict[str, float]:
        """Evaluate model on validation set"""
        y_pred = model.predict(X_val)
        y_pred_proba = model.predict_proba(X_val)[:, 1] if hasattr(model, 'predict_proba') else None

        metrics = {
            'accuracy': accuracy_score(y_val, y_pred),
            'precision': precision_score(y_val, y_pred, average='binary', zero_division=0),
            'recall': recall_score(y_val, y_pred, average='binary', zero_division=0),
            'f1_score': f1_score(y_val, y_pred, average='binary', zero_division=0),
        }

        if y_pred_proba is not None:
            try:
                metrics['roc_auc'] = roc_auc_score(y_val, y_pred_proba)
            except:
                pass

        return metrics

    def evaluate_model(
        self,
        model_artifact: ModelArtifact,
        test_features_df: pd.DataFrame,
        test_labels_df: pd.DataFrame,
        metrics: List[str]
    ) -> Dict[str, float]:
        """
        Evaluate trained model on test set

        Args:
            model_artifact: Trained model artifact
            test_features_df: Test features
            test_labels_df: Test labels
            metrics: List of metrics to compute

        Returns:
            Dictionary of metric values

        Supported metrics:
            - accuracy
            - precision
            - recall
            - f1_score
            - roc_auc
            - confusion_matrix
        """
        self.logger.info("Evaluating model on test set")

        X_test = test_features_df.values if isinstance(test_features_df, pd.DataFrame) else test_features_df
        y_test = test_labels_df.values.ravel() if isinstance(test_labels_df, pd.DataFrame) else test_labels_df.ravel()

        model = model_artifact.model
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None

        results = {}

        for metric in metrics:
            if metric == 'accuracy':
                results['accuracy'] = accuracy_score(y_test, y_pred)
            elif metric == 'precision':
                results['precision'] = precision_score(y_test, y_pred, average='binary', zero_division=0)
            elif metric == 'recall':
                results['recall'] = recall_score(y_test, y_pred, average='binary', zero_division=0)
            elif metric == 'f1_score':
                results['f1_score'] = f1_score(y_test, y_pred, average='binary', zero_division=0)
            elif metric == 'roc_auc' and y_pred_proba is not None:
                try:
                    results['roc_auc'] = roc_auc_score(y_test, y_pred_proba)
                except:
                    self.logger.warning("Could not compute ROC AUC")
            elif metric == 'confusion_matrix':
                results['confusion_matrix'] = confusion_matrix(y_test, y_pred).tolist()

        self.logger.info(f"Evaluation results: {results}")
        return results

    def save_model(self, model_artifact: ModelArtifact, save_path: str):
        """
        Save model artifact to file

        Args:
            model_artifact: Model artifact to save
            save_path: Path to save the model
        """
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        model_artifact.save(str(path))
        self.logger.info(f"Model saved to {save_path}")

    def load_model(self, model_path: str) -> ModelArtifact:
        """
        Load model artifact from file

        Args:
            model_path: Path to the saved model

        Returns:
            Loaded model artifact
        """
        artifact = ModelArtifact.load(model_path)
        self.logger.info(f"Model loaded from {model_path}")
        return artifact
