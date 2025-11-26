"""DataLoaderSkill - Skill for loading and joining data tables"""
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any, Optional
import logging


class DataLoaderSkill:
    """Skill for loading data from various sources and joining tables"""

    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        Initialize DataLoaderSkill

        Args:
            logger: Logger instance
        """
        self.logger = logger or logging.getLogger(__name__)

    def load_data(self, data_path: str, table_specs: List[Dict[str, Any]]) -> Dict[str, pd.DataFrame]:
        """
        Load data tables from specified path

        Args:
            data_path: Path to data directory
            table_specs: List of table specifications, each containing:
                - filename: Name of the file to load
                - format: File format (csv, excel, parquet, etc.)
                - encoding: File encoding (default: utf-8)
                - table_name: Name to use for the loaded DataFrame
                - sep: Separator for CSV files (default: ,)
                - sheet_name: Sheet name for Excel files (default: 0)

        Returns:
            Dictionary mapping table names to DataFrames

        Example:
            table_specs = [
                {
                    'filename': 'users.csv',
                    'format': 'csv',
                    'table_name': 'users',
                    'encoding': 'utf-8'
                },
                {
                    'filename': 'transactions.xlsx',
                    'format': 'excel',
                    'table_name': 'transactions',
                    'sheet_name': 0
                }
            ]
        """
        self.logger.info(f"Loading data from: {data_path}")
        data_path_obj = Path(data_path)

        if not data_path_obj.exists():
            raise FileNotFoundError(f"Data path does not exist: {data_path}")

        loaded_tables = {}

        for spec in table_specs:
            filename = spec['filename']
            file_format = spec.get('format', 'csv').lower()
            table_name = spec.get('table_name', Path(filename).stem)
            encoding = spec.get('encoding', 'utf-8')

            file_path = data_path_obj / filename

            if not file_path.exists():
                self.logger.warning(f"File not found: {file_path}")
                continue

            try:
                self.logger.info(f"Loading table '{table_name}' from {filename}")

                if file_format == 'csv':
                    sep = spec.get('sep', ',')
                    df = pd.read_csv(file_path, encoding=encoding, sep=sep)
                elif file_format in ['excel', 'xlsx', 'xls']:
                    sheet_name = spec.get('sheet_name', 0)
                    df = pd.read_excel(file_path, sheet_name=sheet_name)
                elif file_format == 'parquet':
                    df = pd.read_parquet(file_path)
                elif file_format == 'json':
                    df = pd.read_json(file_path, encoding=encoding)
                else:
                    self.logger.error(f"Unsupported file format: {file_format}")
                    continue

                loaded_tables[table_name] = df
                self.logger.info(f"Loaded {len(df)} rows from '{table_name}'")

            except Exception as e:
                self.logger.error(f"Error loading {filename}: {str(e)}")
                raise

        self.logger.info(f"Successfully loaded {len(loaded_tables)} tables")
        return loaded_tables

    def join_tables(
        self,
        dfs: Dict[str, pd.DataFrame],
        join_specs: List[Dict[str, Any]]
    ) -> pd.DataFrame:
        """
        Join multiple DataFrames according to specifications

        Args:
            dfs: Dictionary of DataFrames
            join_specs: List of join specifications, each containing:
                - left_table: Name of the left table
                - right_table: Name of the right table
                - left_on: Column(s) to join on from left table
                - right_on: Column(s) to join on from right table (optional, defaults to left_on)
                - how: Join type (left, right, inner, outer) - default: left
                - suffixes: Tuple of suffixes for overlapping columns (default: ('_x', '_y'))

        Returns:
            Merged DataFrame

        Example:
            join_specs = [
                {
                    'left_table': 'users',
                    'right_table': 'transactions',
                    'left_on': 'user_id',
                    'right_on': 'user_id',
                    'how': 'left'
                },
                {
                    'left_table': 'result',  # Use 'result' to refer to the previous join result
                    'right_table': 'products',
                    'left_on': 'product_id',
                    'how': 'left'
                }
            ]
        """
        if not join_specs:
            self.logger.warning("No join specifications provided")
            return None

        self.logger.info(f"Starting table joins with {len(join_specs)} specifications")

        result_df = None

        for i, spec in enumerate(join_specs):
            left_table = spec['left_table']
            right_table = spec['right_table']
            left_on = spec['left_on']
            right_on = spec.get('right_on', left_on)
            how = spec.get('how', 'left')
            suffixes = spec.get('suffixes', ('_x', '_y'))

            # Get left DataFrame
            if left_table == 'result' and result_df is not None:
                left_df = result_df
            elif left_table in dfs:
                left_df = dfs[left_table]
            else:
                raise ValueError(f"Left table '{left_table}' not found")

            # Get right DataFrame
            if right_table not in dfs:
                raise ValueError(f"Right table '{right_table}' not found")
            right_df = dfs[right_table]

            self.logger.info(
                f"Join {i+1}: {left_table} ({len(left_df)} rows) "
                f"{how} join {right_table} ({len(right_df)} rows) "
                f"on {left_on}={right_on}"
            )

            # Perform join
            result_df = pd.merge(
                left_df,
                right_df,
                left_on=left_on if isinstance(left_on, list) else [left_on],
                right_on=right_on if isinstance(right_on, list) else [right_on],
                how=how,
                suffixes=suffixes
            )

            self.logger.info(f"Join result: {len(result_df)} rows")

        self.logger.info("All joins completed successfully")
        return result_df

    def get_table_info(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get basic information about a DataFrame

        Args:
            df: DataFrame to analyze

        Returns:
            Dictionary with table information
        """
        return {
            'rows': len(df),
            'columns': len(df.columns),
            'column_names': df.columns.tolist(),
            'dtypes': df.dtypes.to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'memory_usage': df.memory_usage(deep=True).sum(),
        }
