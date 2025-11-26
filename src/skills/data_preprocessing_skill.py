"""DataPreprocessingSkill - Skill for data preprocessing tasks"""
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List
import logging
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler


class DataPreprocessingSkill:
    """Skill for preprocessing data including handling missing values, outliers, and encoding"""

    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        Initialize DataPreprocessingSkill

        Args:
            logger: Logger instance
        """
        self.logger = logger or logging.getLogger(__name__)
        self.encoders = {}  # Store encoders for later use
        self.scalers = {}   # Store scalers for later use

    def handle_missing_values(
        self,
        df: pd.DataFrame,
        strategy_config: Dict[str, Any]
    ) -> pd.DataFrame:
        """
        Handle missing values in DataFrame

        Args:
            df: Input DataFrame
            strategy_config: Configuration for handling missing values
                - columns: List of columns to process (if None, process all)
                - strategy: Strategy to use ('mean', 'median', 'mode', 'constant', 'drop', 'forward_fill', 'backward_fill')
                - fill_value: Value to use for 'constant' strategy
                - column_strategies: Dict mapping column names to specific strategies

        Returns:
            DataFrame with missing values handled

        Example:
            strategy_config = {
                'strategy': 'mean',  # default strategy
                'column_strategies': {
                    'age': {'strategy': 'median'},
                    'name': {'strategy': 'constant', 'fill_value': 'Unknown'},
                    'score': {'strategy': 'mean'}
                }
            }
        """
        self.logger.info("Handling missing values")
        df_copy = df.copy()

        # Get missing value counts before processing
        missing_before = df_copy.isnull().sum()
        self.logger.info(f"Missing values before: {missing_before[missing_before > 0].to_dict()}")

        default_strategy = strategy_config.get('strategy', 'mean')
        column_strategies = strategy_config.get('column_strategies', {})
        columns = strategy_config.get('columns', df_copy.columns.tolist())

        for col in columns:
            if col not in df_copy.columns:
                self.logger.warning(f"Column '{col}' not found in DataFrame")
                continue

            if df_copy[col].isnull().sum() == 0:
                continue

            # Get strategy for this column
            col_config = column_strategies.get(col, {'strategy': default_strategy})
            strategy = col_config.get('strategy', default_strategy)

            try:
                if strategy == 'mean':
                    if pd.api.types.is_numeric_dtype(df_copy[col]):
                        df_copy[col].fillna(df_copy[col].mean(), inplace=True)
                    else:
                        self.logger.warning(f"Cannot apply mean to non-numeric column '{col}', using mode instead")
                        df_copy[col].fillna(df_copy[col].mode()[0] if not df_copy[col].mode().empty else 'Unknown', inplace=True)

                elif strategy == 'median':
                    if pd.api.types.is_numeric_dtype(df_copy[col]):
                        df_copy[col].fillna(df_copy[col].median(), inplace=True)
                    else:
                        self.logger.warning(f"Cannot apply median to non-numeric column '{col}', using mode instead")
                        df_copy[col].fillna(df_copy[col].mode()[0] if not df_copy[col].mode().empty else 'Unknown', inplace=True)

                elif strategy == 'mode':
                    mode_val = df_copy[col].mode()[0] if not df_copy[col].mode().empty else None
                    df_copy[col].fillna(mode_val, inplace=True)

                elif strategy == 'constant':
                    fill_value = col_config.get('fill_value', 0)
                    df_copy[col].fillna(fill_value, inplace=True)

                elif strategy == 'drop':
                    df_copy.dropna(subset=[col], inplace=True)

                elif strategy == 'forward_fill':
                    df_copy[col].fillna(method='ffill', inplace=True)

                elif strategy == 'backward_fill':
                    df_copy[col].fillna(method='bfill', inplace=True)

                else:
                    self.logger.warning(f"Unknown strategy '{strategy}' for column '{col}'")

                self.logger.info(f"Applied '{strategy}' strategy to column '{col}'")

            except Exception as e:
                self.logger.error(f"Error handling missing values in column '{col}': {str(e)}")

        # Get missing value counts after processing
        missing_after = df_copy.isnull().sum()
        self.logger.info(f"Missing values after: {missing_after[missing_after > 0].to_dict()}")

        return df_copy

    def handle_outliers(
        self,
        df: pd.DataFrame,
        method_config: Dict[str, Any]
    ) -> pd.DataFrame:
        """
        Handle outliers in DataFrame

        Args:
            df: Input DataFrame
            method_config: Configuration for handling outliers
                - columns: List of columns to process
                - method: Method to use ('iqr', 'z_score', 'clip', 'remove')
                - iqr_multiplier: Multiplier for IQR method (default: 1.5)
                - z_threshold: Threshold for z-score method (default: 3)
                - clip_limits: Dict with 'lower' and 'upper' percentiles for clipping

        Returns:
            DataFrame with outliers handled

        Example:
            method_config = {
                'columns': ['age', 'salary'],
                'method': 'iqr',
                'iqr_multiplier': 1.5
            }
        """
        self.logger.info("Handling outliers")
        df_copy = df.copy()

        columns = method_config.get('columns', [])
        method = method_config.get('method', 'iqr')

        for col in columns:
            if col not in df_copy.columns:
                self.logger.warning(f"Column '{col}' not found in DataFrame")
                continue

            if not pd.api.types.is_numeric_dtype(df_copy[col]):
                self.logger.warning(f"Column '{col}' is not numeric, skipping")
                continue

            try:
                if method == 'iqr':
                    multiplier = method_config.get('iqr_multiplier', 1.5)
                    Q1 = df_copy[col].quantile(0.25)
                    Q3 = df_copy[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - multiplier * IQR
                    upper_bound = Q3 + multiplier * IQR

                    outliers_count = ((df_copy[col] < lower_bound) | (df_copy[col] > upper_bound)).sum()
                    df_copy[col] = df_copy[col].clip(lower=lower_bound, upper=upper_bound)
                    self.logger.info(f"IQR method: Clipped {outliers_count} outliers in '{col}'")

                elif method == 'z_score':
                    threshold = method_config.get('z_threshold', 3)
                    mean = df_copy[col].mean()
                    std = df_copy[col].std()
                    z_scores = np.abs((df_copy[col] - mean) / std)

                    outliers_count = (z_scores > threshold).sum()
                    df_copy = df_copy[z_scores <= threshold]
                    self.logger.info(f"Z-score method: Removed {outliers_count} outliers in '{col}'")

                elif method == 'clip':
                    clip_limits = method_config.get('clip_limits', {'lower': 0.01, 'upper': 0.99})
                    lower_percentile = df_copy[col].quantile(clip_limits['lower'])
                    upper_percentile = df_copy[col].quantile(clip_limits['upper'])

                    outliers_count = ((df_copy[col] < lower_percentile) | (df_copy[col] > upper_percentile)).sum()
                    df_copy[col] = df_copy[col].clip(lower=lower_percentile, upper=upper_percentile)
                    self.logger.info(f"Clip method: Clipped {outliers_count} outliers in '{col}'")

                elif method == 'remove':
                    multiplier = method_config.get('iqr_multiplier', 1.5)
                    Q1 = df_copy[col].quantile(0.25)
                    Q3 = df_copy[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - multiplier * IQR
                    upper_bound = Q3 + multiplier * IQR

                    original_len = len(df_copy)
                    df_copy = df_copy[(df_copy[col] >= lower_bound) & (df_copy[col] <= upper_bound)]
                    removed_count = original_len - len(df_copy)
                    self.logger.info(f"Remove method: Removed {removed_count} rows with outliers in '{col}'")

            except Exception as e:
                self.logger.error(f"Error handling outliers in column '{col}': {str(e)}")

        return df_copy

    def encode_features(
        self,
        df: pd.DataFrame,
        encoding_config: Dict[str, Any]
    ) -> pd.DataFrame:
        """
        Encode categorical features

        Args:
            df: Input DataFrame
            encoding_config: Configuration for encoding
                - columns: List of columns to encode
                - method: Encoding method ('label', 'onehot', 'ordinal', 'target')
                - drop_first: Whether to drop first column in one-hot encoding
                - column_encodings: Dict mapping columns to specific encoding configs

        Returns:
            DataFrame with encoded features

        Example:
            encoding_config = {
                'column_encodings': {
                    'gender': {'method': 'label'},
                    'city': {'method': 'onehot', 'drop_first': True},
                    'education': {'method': 'ordinal', 'order': ['high_school', 'bachelor', 'master', 'phd']}
                }
            }
        """
        self.logger.info("Encoding categorical features")
        df_copy = df.copy()

        default_method = encoding_config.get('method', 'label')
        column_encodings = encoding_config.get('column_encodings', {})
        columns = encoding_config.get('columns', list(column_encodings.keys()))

        for col in columns:
            if col not in df_copy.columns:
                self.logger.warning(f"Column '{col}' not found in DataFrame")
                continue

            col_config = column_encodings.get(col, {'method': default_method})
            method = col_config.get('method', default_method)

            try:
                if method == 'label':
                    le = LabelEncoder()
                    df_copy[col] = le.fit_transform(df_copy[col].astype(str))
                    self.encoders[col] = le
                    self.logger.info(f"Label encoded column '{col}'")

                elif method == 'onehot':
                    drop_first = col_config.get('drop_first', False)
                    prefix = col_config.get('prefix', col)
                    dummies = pd.get_dummies(df_copy[col], prefix=prefix, drop_first=drop_first)
                    df_copy = pd.concat([df_copy.drop(columns=[col]), dummies], axis=1)
                    self.logger.info(f"One-hot encoded column '{col}' into {len(dummies.columns)} columns")

                elif method == 'ordinal':
                    order = col_config.get('order', None)
                    if order:
                        df_copy[col] = df_copy[col].map({v: i for i, v in enumerate(order)})
                    else:
                        # Use label encoding if no order specified
                        le = LabelEncoder()
                        df_copy[col] = le.fit_transform(df_copy[col].astype(str))
                        self.encoders[col] = le
                    self.logger.info(f"Ordinal encoded column '{col}'")

                else:
                    self.logger.warning(f"Unknown encoding method '{method}' for column '{col}'")

            except Exception as e:
                self.logger.error(f"Error encoding column '{col}': {str(e)}")

        return df_copy

    def convert_data_types(
        self,
        df: pd.DataFrame,
        conversion_config: Dict[str, Any]
    ) -> pd.DataFrame:
        """
        Convert data types of columns

        Args:
            df: Input DataFrame
            conversion_config: Configuration for type conversion
                - conversions: Dict mapping column names to target types

        Returns:
            DataFrame with converted data types

        Example:
            conversion_config = {
                'conversions': {
                    'user_id': 'str',
                    'age': 'int',
                    'score': 'float',
                    'date': 'datetime'
                }
            }
        """
        self.logger.info("Converting data types")
        df_copy = df.copy()

        conversions = conversion_config.get('conversions', {})

        for col, target_type in conversions.items():
            if col not in df_copy.columns:
                self.logger.warning(f"Column '{col}' not found in DataFrame")
                continue

            try:
                if target_type in ['int', 'int64', 'int32']:
                    df_copy[col] = pd.to_numeric(df_copy[col], errors='coerce').astype('Int64')
                elif target_type in ['float', 'float64', 'float32']:
                    df_copy[col] = pd.to_numeric(df_copy[col], errors='coerce').astype(float)
                elif target_type in ['str', 'string', 'object']:
                    df_copy[col] = df_copy[col].astype(str)
                elif target_type in ['datetime', 'datetime64']:
                    df_copy[col] = pd.to_datetime(df_copy[col], errors='coerce')
                elif target_type == 'category':
                    df_copy[col] = df_copy[col].astype('category')
                elif target_type == 'bool':
                    df_copy[col] = df_copy[col].astype(bool)
                else:
                    self.logger.warning(f"Unknown target type '{target_type}' for column '{col}'")
                    continue

                self.logger.info(f"Converted column '{col}' to {target_type}")

            except Exception as e:
                self.logger.error(f"Error converting column '{col}' to {target_type}: {str(e)}")

        return df_copy

    def normalize_features(
        self,
        df: pd.DataFrame,
        normalization_config: Dict[str, Any]
    ) -> pd.DataFrame:
        """
        Normalize numerical features

        Args:
            df: Input DataFrame
            normalization_config: Configuration for normalization
                - columns: List of columns to normalize
                - method: Normalization method ('standard', 'minmax')

        Returns:
            DataFrame with normalized features
        """
        self.logger.info("Normalizing features")
        df_copy = df.copy()

        columns = normalization_config.get('columns', [])
        method = normalization_config.get('method', 'standard')

        numeric_cols = [col for col in columns if col in df_copy.columns and pd.api.types.is_numeric_dtype(df_copy[col])]

        if not numeric_cols:
            self.logger.warning("No numeric columns to normalize")
            return df_copy

        try:
            if method == 'standard':
                scaler = StandardScaler()
                df_copy[numeric_cols] = scaler.fit_transform(df_copy[numeric_cols])
                self.scalers['standard'] = scaler
                self.logger.info(f"Standard normalized {len(numeric_cols)} columns")

            elif method == 'minmax':
                scaler = MinMaxScaler()
                df_copy[numeric_cols] = scaler.fit_transform(df_copy[numeric_cols])
                self.scalers['minmax'] = scaler
                self.logger.info(f"MinMax normalized {len(numeric_cols)} columns")

        except Exception as e:
            self.logger.error(f"Error normalizing features: {str(e)}")

        return df_copy
