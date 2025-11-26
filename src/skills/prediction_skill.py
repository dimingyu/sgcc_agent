"""PredictionSkill - Skill for generating predictions and formatting output"""
import pandas as pd
from typing import Dict, Any, Optional
import logging
from pathlib import Path
from .model_training_skill import ModelArtifact


class PredictionSkill:
    """Skill for generating predictions and formatting output"""

    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        Initialize PredictionSkill

        Args:
            logger: Logger instance
        """
        self.logger = logger or logging.getLogger(__name__)

    def generate_prediction(
        self,
        model_artifact: ModelArtifact,
        test_features_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Generate predictions using trained model

        Args:
            model_artifact: Trained model artifact
            test_features_df: Test features DataFrame

        Returns:
            DataFrame with predictions

        The output DataFrame contains:
            - prediction: Binary prediction (0 or 1)
            - prediction_proba: Prediction probability (if available)
        """
        self.logger.info(f"Generating predictions for {len(test_features_df)} samples")

        model = model_artifact.model
        X_test = test_features_df.values if isinstance(test_features_df, pd.DataFrame) else test_features_df

        # Generate predictions
        predictions = model.predict(X_test)

        # Create results DataFrame
        results_df = pd.DataFrame({
            'prediction': predictions
        })

        # Add probabilities if available
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(X_test)
            results_df['prediction_proba'] = probabilities[:, 1]  # Probability of class 1
            results_df['prediction_proba_0'] = probabilities[:, 0]  # Probability of class 0

        self.logger.info(
            f"Predictions generated. Positive class: {(predictions == 1).sum()}, "
            f"Negative class: {(predictions == 0).sum()}"
        )

        return results_df

    def format_output(
        self,
        predictions_df: pd.DataFrame,
        original_data_df: pd.DataFrame,
        output_config: Dict[str, Any]
    ) -> str:
        """
        Format prediction output and save to file

        Args:
            predictions_df: DataFrame with predictions
            original_data_df: Original data DataFrame (to join with predictions)
            output_config: Output configuration including:
                - output_path: Path to save output file
                - filename: Name of the output file
                - format: Output format (csv, excel, parquet, json)
                - include_columns: List of columns to include from original data
                - sep: Separator for CSV files (default: ,)
                - index: Whether to include index (default: False)

        Returns:
            Path to the saved output file

        Example:
            output_config = {
                'output_path': './output',
                'filename': 'predictions.csv',
                'format': 'csv',
                'include_columns': ['user_id', 'name'],
                'index': False
            }
        """
        self.logger.info("Formatting prediction output")

        # Get configuration
        output_path = output_config.get('output_path', './output')
        filename = output_config.get('filename', 'predictions.csv')
        file_format = output_config.get('format', 'csv')
        include_columns = output_config.get('include_columns', [])
        sep = output_config.get('sep', ',')
        include_index = output_config.get('index', False)

        # Create output directory
        output_dir = Path(output_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Prepare output DataFrame
        if include_columns:
            # Select specified columns from original data
            selected_cols = [col for col in include_columns if col in original_data_df.columns]
            output_df = original_data_df[selected_cols].copy()
        else:
            # Include all columns from original data
            output_df = original_data_df.copy()

        # Add predictions
        output_df = pd.concat([output_df.reset_index(drop=True), predictions_df.reset_index(drop=True)], axis=1)

        # Save to file
        output_file_path = output_dir / filename

        try:
            if file_format == 'csv':
                output_df.to_csv(output_file_path, index=include_index, sep=sep, encoding='utf-8')
            elif file_format in ['excel', 'xlsx']:
                output_df.to_excel(output_file_path, index=include_index)
            elif file_format == 'parquet':
                output_df.to_parquet(output_file_path, index=include_index)
            elif file_format == 'json':
                output_df.to_json(output_file_path, orient='records', force_ascii=False)
            else:
                self.logger.warning(f"Unsupported format '{file_format}', defaulting to CSV")
                output_df.to_csv(output_file_path.with_suffix('.csv'), index=include_index, sep=sep, encoding='utf-8')

            self.logger.info(f"Predictions saved to {output_file_path}")
            return str(output_file_path)

        except Exception as e:
            self.logger.error(f"Error saving predictions: {str(e)}")
            raise

    def get_prediction_summary(self, predictions_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get summary statistics of predictions

        Args:
            predictions_df: DataFrame with predictions

        Returns:
            Dictionary with prediction summary
        """
        summary = {}

        if 'prediction' in predictions_df.columns:
            summary['total_predictions'] = len(predictions_df)
            summary['positive_predictions'] = (predictions_df['prediction'] == 1).sum()
            summary['negative_predictions'] = (predictions_df['prediction'] == 0).sum()
            summary['positive_rate'] = summary['positive_predictions'] / summary['total_predictions']

        if 'prediction_proba' in predictions_df.columns:
            summary['avg_probability'] = predictions_df['prediction_proba'].mean()
            summary['max_probability'] = predictions_df['prediction_proba'].max()
            summary['min_probability'] = predictions_df['prediction_proba'].min()

        return summary
