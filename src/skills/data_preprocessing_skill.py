"""DataPreprocessingSkill - Skill for data preprocessing tasks"""
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List
import logging
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from gensim.models import Word2Vec
from sklearn.decomposition import PCA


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
        self.word2vec_models = {}  # Store word2vec models for categorical features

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
        Encode categorical features with enhanced methods

        Supported encoding methods:
        1. label: Label encoding (categorical -> integer)
        2. onehot: One-hot encoding (categorical -> binary columns)
        3. ordinal: Ordinal encoding with custom order
        4. word2vec: Word2Vec embedding for categorical values
        5. word2vec_sum: Word2Vec with aggregation (sum/mean) for multi-value columns
        6. word2vec_pca: Word2Vec with PCA dimensionality reduction

        Args:
            df: Input DataFrame
            encoding_config: Configuration for encoding
                - columns: List of columns to encode
                - method: Encoding method ('label', 'onehot', 'ordinal', 'word2vec', 'word2vec_sum', 'word2vec_pca')
                - drop_first: Whether to drop first column in one-hot encoding
                - column_encodings: Dict mapping columns to specific encoding configs

        Returns:
            DataFrame with encoded features

        Example:
            encoding_config = {
                'column_encodings': {
                    'gender': {'method': 'label'},
                    'city': {'method': 'onehot', 'drop_first': True},
                    'education': {'method': 'ordinal', 'order': ['high_school', 'bachelor', 'master', 'phd']},
                    'job': {
                        'method': 'word2vec',
                        'vector_size': 10,
                        'window': 3,
                        'min_count': 1
                    },
                    'interests': {
                        'method': 'word2vec_sum',
                        'separator': ',',  # for multi-value columns like "sports,music,reading"
                        'vector_size': 20,
                        'aggregation': 'mean'  # or 'sum'
                    },
                    'category': {
                        'method': 'word2vec_pca',
                        'vector_size': 50,
                        'n_components': 10  # reduce to 10 dimensions
                    }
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

                elif method == 'word2vec':
                    # Word2Vec encoding for categorical features
                    df_copy = self._encode_word2vec(df_copy, col, col_config)

                elif method == 'word2vec_sum':
                    # Word2Vec with aggregation for multi-value columns
                    df_copy = self._encode_word2vec_sum(df_copy, col, col_config)

                elif method == 'word2vec_pca':
                    # Word2Vec with PCA dimensionality reduction
                    df_copy = self._encode_word2vec_pca(df_copy, col, col_config)

                else:
                    self.logger.warning(f"Unknown encoding method '{method}' for column '{col}'")

            except Exception as e:
                self.logger.error(f"Error encoding column '{col}': {str(e)}")

        return df_copy

    def _encode_word2vec(
        self,
        df: pd.DataFrame,
        col: str,
        config: Dict[str, Any]
    ) -> pd.DataFrame:
        """
        Encode categorical column using Word2Vec embeddings

        Args:
            df: Input DataFrame
            col: Column name to encode
            config: Configuration dict with Word2Vec parameters
                - vector_size: Dimension of word vectors (default: 10)
                - window: Context window size (default: 3)
                - min_count: Minimum word frequency (default: 1)
                - epochs: Number of training epochs (default: 10)
                - sg: Training algorithm (0=CBOW, 1=Skip-gram, default: 0)

        Returns:
            DataFrame with Word2Vec encoded features
        """
        # Get Word2Vec parameters
        vector_size = config.get('vector_size', 10)
        window = config.get('window', 3)
        min_count = config.get('min_count', 1)
        epochs = config.get('epochs', 10)
        sg = config.get('sg', 0)

        # Convert categorical values to strings and prepare for Word2Vec
        categories = df[col].astype(str).tolist()

        # Create sentences (each category as a sentence with single word)
        sentences = [[cat] for cat in categories]

        # Train Word2Vec model
        model = Word2Vec(
            sentences=sentences,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            epochs=epochs,
            sg=sg,
            workers=1,
            seed=42
        )

        # Store the model
        self.word2vec_models[col] = model

        # Generate embeddings for each category
        embeddings = []
        for cat in categories:
            if cat in model.wv:
                embeddings.append(model.wv[cat])
            else:
                # Use zero vector for unknown categories
                embeddings.append(np.zeros(vector_size))

        embeddings = np.array(embeddings)

        # Create new columns for embeddings
        embedding_cols = [f"{col}_w2v_{i}" for i in range(vector_size)]
        embedding_df = pd.DataFrame(embeddings, columns=embedding_cols, index=df.index)

        # Drop original column and add embedding columns
        df = df.drop(columns=[col])
        df = pd.concat([df, embedding_df], axis=1)

        self.logger.info(f"Word2Vec encoded column '{col}' into {vector_size} dimensions")
        return df

    def _encode_word2vec_sum(
        self,
        df: pd.DataFrame,
        col: str,
        config: Dict[str, Any]
    ) -> pd.DataFrame:
        """
        Encode multi-value categorical column using Word2Vec with aggregation

        For columns like "sports,music,reading", encode each value and aggregate vectors.

        Args:
            df: Input DataFrame
            col: Column name to encode
            config: Configuration dict with Word2Vec parameters
                - separator: Delimiter for multi-value columns (default: ',')
                - aggregation: Aggregation method ('sum' or 'mean', default: 'mean')
                - vector_size: Dimension of word vectors (default: 10)
                - window: Context window size (default: 3)
                - min_count: Minimum word frequency (default: 1)
                - epochs: Number of training epochs (default: 10)

        Returns:
            DataFrame with aggregated Word2Vec encoded features
        """
        # Get parameters
        separator = config.get('separator', ',')
        aggregation = config.get('aggregation', 'mean')
        vector_size = config.get('vector_size', 10)
        window = config.get('window', 3)
        min_count = config.get('min_count', 1)
        epochs = config.get('epochs', 10)
        sg = config.get('sg', 0)

        # Split multi-value columns
        all_values = []
        split_values = []
        for val in df[col].astype(str):
            values = [v.strip() for v in val.split(separator) if v.strip()]
            split_values.append(values)
            all_values.extend(values)

        # Create sentences for Word2Vec training
        sentences = [[val] for val in all_values if val]

        # Train Word2Vec model
        model = Word2Vec(
            sentences=sentences,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            epochs=epochs,
            sg=sg,
            workers=1,
            seed=42
        )

        # Store the model
        self.word2vec_models[f"{col}_sum"] = model

        # Generate aggregated embeddings
        embeddings = []
        for values in split_values:
            if not values:
                embeddings.append(np.zeros(vector_size))
            else:
                vectors = []
                for val in values:
                    if val in model.wv:
                        vectors.append(model.wv[val])

                if vectors:
                    if aggregation == 'sum':
                        embeddings.append(np.sum(vectors, axis=0))
                    else:  # mean
                        embeddings.append(np.mean(vectors, axis=0))
                else:
                    embeddings.append(np.zeros(vector_size))

        embeddings = np.array(embeddings)

        # Create new columns for embeddings
        embedding_cols = [f"{col}_w2v_sum_{i}" for i in range(vector_size)]
        embedding_df = pd.DataFrame(embeddings, columns=embedding_cols, index=df.index)

        # Drop original column and add embedding columns
        df = df.drop(columns=[col])
        df = pd.concat([df, embedding_df], axis=1)

        self.logger.info(f"Word2Vec-Sum encoded column '{col}' into {vector_size} dimensions using {aggregation}")
        return df

    def _encode_word2vec_pca(
        self,
        df: pd.DataFrame,
        col: str,
        config: Dict[str, Any]
    ) -> pd.DataFrame:
        """
        Encode categorical column using Word2Vec embeddings with PCA dimensionality reduction

        Args:
            df: Input DataFrame
            col: Column name to encode
            config: Configuration dict with Word2Vec and PCA parameters
                - vector_size: Initial dimension of word vectors (default: 50)
                - n_components: Target dimensions after PCA (default: 10)
                - window: Context window size (default: 3)
                - min_count: Minimum word frequency (default: 1)
                - epochs: Number of training epochs (default: 10)

        Returns:
            DataFrame with PCA-reduced Word2Vec encoded features
        """
        # Get parameters
        vector_size = config.get('vector_size', 50)
        n_components = config.get('n_components', 10)
        window = config.get('window', 3)
        min_count = config.get('min_count', 1)
        epochs = config.get('epochs', 10)
        sg = config.get('sg', 0)

        # Convert categorical values to strings
        categories = df[col].astype(str).tolist()

        # Create sentences
        sentences = [[cat] for cat in categories]

        # Train Word2Vec model
        model = Word2Vec(
            sentences=sentences,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            epochs=epochs,
            sg=sg,
            workers=1,
            seed=42
        )

        # Store the model
        self.word2vec_models[f"{col}_pca"] = model

        # Generate embeddings
        embeddings = []
        for cat in categories:
            if cat in model.wv:
                embeddings.append(model.wv[cat])
            else:
                embeddings.append(np.zeros(vector_size))

        embeddings = np.array(embeddings)

        # Apply PCA for dimensionality reduction
        pca = PCA(n_components=min(n_components, vector_size, len(embeddings)))
        embeddings_pca = pca.fit_transform(embeddings)

        # Store PCA model
        self.encoders[f"{col}_pca"] = pca

        self.logger.info(f"PCA explained variance ratio: {pca.explained_variance_ratio_.sum():.4f}")

        # Create new columns for PCA embeddings
        embedding_cols = [f"{col}_w2v_pca_{i}" for i in range(embeddings_pca.shape[1])]
        embedding_df = pd.DataFrame(embeddings_pca, columns=embedding_cols, index=df.index)

        # Drop original column and add embedding columns
        df = df.drop(columns=[col])
        df = pd.concat([df, embedding_df], axis=1)

        self.logger.info(f"Word2Vec-PCA encoded column '{col}' from {vector_size} to {embeddings_pca.shape[1]} dimensions")
        return df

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
