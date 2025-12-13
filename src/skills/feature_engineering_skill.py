"""FeatureEngineeringSkill - Skill for feature engineering tasks"""
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List, Callable
import logging
from datetime import datetime
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
from sklearn.ensemble import RandomForestClassifier


class FeatureEngineeringSkill:
    """Skill for feature engineering including generation and selection"""

    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        Initialize FeatureEngineeringSkill

        Args:
            logger: Logger instance
        """
        self.logger = logger or logging.getLogger(__name__)

    def generate_features(
        self,
        df: pd.DataFrame,
        feature_specs: List[Dict[str, Any]]
    ) -> pd.DataFrame:
        """
        Generate features based on specifications

        Args:
            df: Input DataFrame
            feature_specs: List of feature specifications

        Returns:
            DataFrame with generated features

        Supported feature types:
            - date_diff: Calculate difference between two date columns
            - date_extract: Extract components from date (year, month, day, etc.)
            - aggregation: Group by and aggregate
            - arithmetic: Arithmetic operations between columns
            - binning: Bin continuous values into categories
            - interaction: Create interaction features
            - polynomial: Create polynomial features
            - ratio: Calculate ratio between columns

        Example:
            feature_specs = [
                {
                    'type': 'date_diff',
                    'col1': 'end_date',
                    'col2': 'start_date',
                    'new_col': 'duration_days',
                    'unit': 'days'
                },
                {
                    'type': 'date_extract',
                    'col': 'order_date',
                    'components': ['year', 'month', 'day', 'dayofweek']
                },
                {
                    'type': 'aggregation',
                    'target_col': 'amount',
                    'group_by': ['customer_id'],
                    'agg_funcs': ['mean', 'sum', 'count']
                },
                {
                    'type': 'arithmetic',
                    'operation': 'multiply',
                    'col1': 'quantity',
                    'col2': 'unit_price',
                    'new_col': 'total_price'
                },
                {
                    'type': 'binning',
                    'col': 'age',
                    'bins': [0, 18, 35, 50, 100],
                    'labels': ['child', 'young', 'middle', 'senior'],
                    'new_col': 'age_group'
                }
            ]
        """
        self.logger.info(f"Generating {len(feature_specs)} feature(s)")
        df_copy = df.copy()

        for spec in feature_specs:
            # Skip if spec is not a dictionary
            if not isinstance(spec, dict):
                self.logger.warning(f"Skipping invalid feature spec (not a dict): {spec}")
                continue

            feature_type = spec.get('type')

            try:
                if feature_type == 'date_diff':
                    df_copy = self._generate_date_diff(df_copy, spec)
                elif feature_type == 'date_extract':
                    df_copy = self._generate_date_extract(df_copy, spec)
                elif feature_type == 'aggregation':
                    df_copy = self._generate_aggregation(df_copy, spec)
                elif feature_type == 'arithmetic':
                    df_copy = self._generate_arithmetic(df_copy, spec)
                elif feature_type == 'binning':
                    df_copy = self._generate_binning(df_copy, spec)
                elif feature_type == 'interaction':
                    df_copy = self._generate_interaction(df_copy, spec)
                elif feature_type == 'ratio':
                    df_copy = self._generate_ratio(df_copy, spec)
                else:
                    self.logger.warning(f"Unknown feature type: {feature_type}")

            except Exception as e:
                self.logger.error(f"Error generating feature of type '{feature_type}': {str(e)}")

        self.logger.info(f"Feature generation completed. DataFrame now has {len(df_copy.columns)} columns")
        return df_copy

    def _generate_date_diff(self, df: pd.DataFrame, spec: Dict[str, Any]) -> pd.DataFrame:
        """Generate date difference feature"""
        col1 = spec['col1']
        col2 = spec['col2']
        new_col = spec['new_col']
        unit = spec.get('unit', 'days')

        # Ensure columns are datetime
        df[col1] = pd.to_datetime(df[col1])
        df[col2] = pd.to_datetime(df[col2])

        diff = df[col1] - df[col2]

        if unit == 'days':
            df[new_col] = diff.dt.days
        elif unit == 'hours':
            df[new_col] = diff.dt.total_seconds() / 3600
        elif unit == 'minutes':
            df[new_col] = diff.dt.total_seconds() / 60
        elif unit == 'seconds':
            df[new_col] = diff.dt.total_seconds()
        else:
            df[new_col] = diff.dt.days

        self.logger.info(f"Created date difference feature '{new_col}'")
        return df

    def _generate_date_extract(self, df: pd.DataFrame, spec: Dict[str, Any]) -> pd.DataFrame:
        """Extract components from date column"""
        col = spec['col']
        components = spec.get('components', ['year', 'month', 'day'])
        prefix = spec.get('prefix', col)

        # Ensure column is datetime
        df[col] = pd.to_datetime(df[col])

        for component in components:
            new_col = f"{prefix}_{component}"
            if component == 'year':
                df[new_col] = df[col].dt.year
            elif component == 'month':
                df[new_col] = df[col].dt.month
            elif component == 'day':
                df[new_col] = df[col].dt.day
            elif component == 'dayofweek':
                df[new_col] = df[col].dt.dayofweek
            elif component == 'dayofyear':
                df[new_col] = df[col].dt.dayofyear
            elif component == 'quarter':
                df[new_col] = df[col].dt.quarter
            elif component == 'hour':
                df[new_col] = df[col].dt.hour
            elif component == 'minute':
                df[new_col] = df[col].dt.minute
            elif component == 'is_weekend':
                df[new_col] = df[col].dt.dayofweek.isin([5, 6]).astype(int)

            self.logger.info(f"Extracted '{component}' from '{col}' as '{new_col}'")

        return df

    def _generate_aggregation(self, df: pd.DataFrame, spec: Dict[str, Any]) -> pd.DataFrame:
        """Generate aggregation features"""
        target_col = spec['target_col']
        group_by = spec['group_by']
        agg_funcs = spec.get('agg_funcs', ['mean'])
        prefix = spec.get('prefix', f"{target_col}")

        for func in agg_funcs:
            new_col = f"{prefix}_{func}_by_{'_'.join(group_by)}"
            agg_result = df.groupby(group_by)[target_col].transform(func)
            df[new_col] = agg_result
            self.logger.info(f"Created aggregation feature '{new_col}'")

        return df

    def _generate_arithmetic(self, df: pd.DataFrame, spec: Dict[str, Any]) -> pd.DataFrame:
        """Generate arithmetic feature"""
        operation = spec['operation']
        col1 = spec['col1']
        col2 = spec.get('col2')
        new_col = spec['new_col']
        constant = spec.get('constant')

        if operation == 'add':
            if col2:
                df[new_col] = df[col1] + df[col2]
            elif constant is not None:
                df[new_col] = df[col1] + constant
        elif operation == 'subtract':
            if col2:
                df[new_col] = df[col1] - df[col2]
            elif constant is not None:
                df[new_col] = df[col1] - constant
        elif operation == 'multiply':
            if col2:
                df[new_col] = df[col1] * df[col2]
            elif constant is not None:
                df[new_col] = df[col1] * constant
        elif operation == 'divide':
            if col2:
                df[new_col] = df[col1] / (df[col2] + 1e-10)  # Avoid division by zero
            elif constant is not None:
                df[new_col] = df[col1] / (constant + 1e-10)
        elif operation == 'power':
            if constant is not None:
                df[new_col] = df[col1] ** constant
        elif operation == 'log':
            df[new_col] = np.log1p(df[col1])  # log(1 + x) to handle zeros

        self.logger.info(f"Created arithmetic feature '{new_col}' using operation '{operation}'")
        return df

    def _generate_binning(self, df: pd.DataFrame, spec: Dict[str, Any]) -> pd.DataFrame:
        """Generate binning feature"""
        col = spec['col']
        bins = spec.get('bins')
        labels = spec.get('labels')
        new_col = spec['new_col']
        n_bins = spec.get('n_bins')

        if bins:
            df[new_col] = pd.cut(df[col], bins=bins, labels=labels, include_lowest=True)
        elif n_bins:
            df[new_col] = pd.qcut(df[col], q=n_bins, labels=labels, duplicates='drop')

        self.logger.info(f"Created binning feature '{new_col}'")
        return df

    def _generate_interaction(self, df: pd.DataFrame, spec: Dict[str, Any]) -> pd.DataFrame:
        """Generate interaction features"""
        cols = spec['cols']
        new_col = spec.get('new_col', '_x_'.join(cols))

        # Create interaction by multiplying columns
        df[new_col] = df[cols[0]]
        for col in cols[1:]:
            df[new_col] = df[new_col] * df[col]

        self.logger.info(f"Created interaction feature '{new_col}'")
        return df

    def _generate_ratio(self, df: pd.DataFrame, spec: Dict[str, Any]) -> pd.DataFrame:
        """Generate ratio feature"""
        numerator = spec['numerator']
        denominator = spec['denominator']
        new_col = spec['new_col']

        df[new_col] = df[numerator] / (df[denominator] + 1e-10)  # Avoid division by zero

        self.logger.info(f"Created ratio feature '{new_col}'")
        return df

    def select_features(
        self,
        df: pd.DataFrame,
        target_col: str,
        selection_method: str,
        params: Dict[str, Any]
    ) -> pd.DataFrame:
        """
        Select features based on various methods

        Args:
            df: Input DataFrame
            target_col: Target column name
            selection_method: Feature selection method
                - 'k_best': Select K best features
                - 'variance': Remove low variance features
                - 'correlation': Remove highly correlated features
                - 'rfe': Recursive feature elimination
                - 'importance': Use feature importance from tree-based model
            params: Parameters for the selection method

        Returns:
            DataFrame with selected features

        Example:
            params = {
                'k': 10,  # For k_best
                'score_func': 'f_classif'  # For k_best
            }
        """
        self.logger.info(f"Selecting features using method: {selection_method}")
        df_copy = df.copy()

        # Separate features and target
        if target_col not in df_copy.columns:
            self.logger.error(f"Target column '{target_col}' not found")
            return df_copy

        y = df_copy[target_col]
        X = df_copy.drop(columns=[target_col])

        # Get only numeric columns
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        X_numeric = X[numeric_cols]

        # Check for NaN values and handle them
        if X_numeric.isnull().any().any():
            self.logger.warning("Found NaN values in features, filling with column means")
            X_numeric = X_numeric.fillna(X_numeric.mean())

        try:
            if selection_method == 'k_best':
                k = params.get('k', 10)
                score_func_name = params.get('score_func', 'f_classif')

                if score_func_name == 'f_classif':
                    score_func = f_classif
                elif score_func_name == 'mutual_info_classif':
                    score_func = mutual_info_classif
                else:
                    score_func = f_classif

                selector = SelectKBest(score_func=score_func, k=min(k, len(numeric_cols)))
                X_selected = selector.fit_transform(X_numeric, y)
                selected_features = X_numeric.columns[selector.get_support()].tolist()

                self.logger.info(f"Selected {len(selected_features)} features using K-best")
                df_copy = pd.concat([X[selected_features], y], axis=1)

            elif selection_method == 'variance':
                threshold = params.get('threshold', 0.01)
                variances = X_numeric.var()
                selected_features = variances[variances > threshold].index.tolist()

                self.logger.info(f"Selected {len(selected_features)} features with variance > {threshold}")
                df_copy = pd.concat([X[selected_features], y], axis=1)

            elif selection_method == 'correlation':
                threshold = params.get('threshold', 0.95)
                corr_matrix = X_numeric.corr().abs()

                # Find upper triangle of correlation matrix
                upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

                # Find features with correlation greater than threshold
                to_drop = [column for column in upper.columns if any(upper[column] > threshold)]

                selected_features = [col for col in numeric_cols if col not in to_drop]
                self.logger.info(f"Removed {len(to_drop)} highly correlated features")
                df_copy = pd.concat([X[selected_features], y], axis=1)

            elif selection_method == 'rfe':
                n_features = params.get('n_features', 10)
                estimator = RandomForestClassifier(n_estimators=50, random_state=42)
                selector = RFE(estimator, n_features_to_select=min(n_features, len(numeric_cols)))
                selector.fit(X_numeric, y)

                selected_features = X_numeric.columns[selector.get_support()].tolist()
                self.logger.info(f"Selected {len(selected_features)} features using RFE")
                df_copy = pd.concat([X[selected_features], y], axis=1)

            elif selection_method == 'importance':
                threshold = params.get('threshold', 0.01)
                estimator = RandomForestClassifier(n_estimators=100, random_state=42)
                estimator.fit(X_numeric, y)

                importances = estimator.feature_importances_
                selected_features = X_numeric.columns[importances > threshold].tolist()

                self.logger.info(f"Selected {len(selected_features)} features with importance > {threshold}")
                df_copy = pd.concat([X[selected_features], y], axis=1)

            else:
                self.logger.warning(f"Unknown selection method: {selection_method}")

        except Exception as e:
            self.logger.error(f"Error in feature selection: {str(e)}")

        return df_copy

    def get_feature_statistics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get statistics about features

        Args:
            df: DataFrame

        Returns:
            Dictionary with feature statistics
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

        return {
            'total_features': len(df.columns),
            'numeric_features': len(numeric_cols),
            'categorical_features': len(categorical_cols),
            'numeric_feature_names': numeric_cols,
            'categorical_feature_names': categorical_cols,
        }
