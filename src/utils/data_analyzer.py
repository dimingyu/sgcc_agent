"""Automatic data analysis using LLM to understand data structure"""
import os
import json
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any, Optional, Union
from semantic_kernel.connectors.ai.ollama import OllamaChatCompletion
from semantic_kernel.connectors.ai.chat_completion_client_base import ChatCompletionClientBase
from semantic_kernel.contents import ChatHistory
from semantic_kernel import Kernel


class DataAnalyzer:
    """Automatically analyze data and generate data_info and preferences using LLM"""

    def __init__(self,
                 config: Optional[Union['Config', None]] = None,
                 ai_model_id: Optional[str] = None,
                 host: Optional[str] = None,
                 max_retries: int = 3):
        """
        Initialize DataAnalyzer with LLM service

        Args:
            config: Config object (recommended). If provided, ai_model_id and host from config.
            ai_model_id: Model ID for Ollama (optional, overrides config)
            host: Ollama host URL (optional, overrides config)
            max_retries: Maximum number of retries for config generation (default: 3)
        """
        # Get configuration from Config object or use defaults/parameters
        self.config = config
        if config is not None:
            self.ai_model_id = ai_model_id or config.get('ollama.model', 'qwen3-coder:30b')
            self.host = host or config.get('ollama.host', 'http://114.212.84.40:57562')
        else:
            self.ai_model_id = ai_model_id or 'qwen3-coder:30b'
            self.host = host or 'http://114.212.84.40:57562'

        self.kernel = Kernel()
        self.service = OllamaChatCompletion(
            ai_model_id=self.ai_model_id,
            host=self.host
        )
        self.kernel.add_service(self.service)
        self.max_retries = max_retries

    def analyze_csv_files(self, data_path: str) -> Dict[str, Any]:
        """
        Analyze CSV files in a directory

        Args:
            data_path: Path to directory containing CSV files

        Returns:
            Dictionary with file information including categorical value distributions
        """
        path = Path(data_path)
        if not path.exists():
            raise FileNotFoundError(f"Data path not found: {data_path}")

        file_info = {}

        for csv_file in path.glob("*.csv"):
            try:
                # Read full file to get complete information
                df = pd.read_csv(csv_file)

                # Identify categorical columns (object type)
                categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

                # Get unique values for categorical columns
                categorical_values = {}
                for col in categorical_cols:
                    unique_vals = df[col].dropna().unique().tolist()
                    # Limit to reasonable number of unique values
                    if len(unique_vals) <= 20:
                        categorical_values[col] = unique_vals

                file_info[csv_file.name] = {
                    'filename': csv_file.name,
                    'columns': list(df.columns),
                    'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
                    'sample_data': df.head(3).to_dict('records'),
                    'shape': f"{len(df)} rows, {len(df.columns)} columns",
                    'categorical_columns': categorical_cols,
                    'categorical_values': categorical_values
                }
            except Exception as e:
                file_info[csv_file.name] = {'error': str(e)}

        return file_info

    def validate_data_info(self, data_info: Dict[str, Any], file_info: Dict[str, Any]) -> List[str]:
        """
        Validate data_info configuration

        Args:
            data_info: Generated data_info configuration
            file_info: File information with actual column names

        Returns:
            List of error messages (empty if valid)
        """
        errors = []

        # Check if required fields exist
        required_fields = ['data_path', 'table_specs', 'join_specs', 'target_column']
        for field in required_fields:
            if field not in data_info:
                errors.append(f"缺少必需字段: {field}")

        if errors:
            return errors

        # Collect all available columns from all tables
        all_columns = {}
        for spec in data_info.get('table_specs', []):
            table_name = spec.get('table_name')
            filename = spec.get('filename')
            if filename in file_info and 'columns' in file_info[filename]:
                all_columns[table_name] = file_info[filename]['columns']

        # Validate join specs
        for i, join_spec in enumerate(data_info.get('join_specs', [])):
            left_table = join_spec.get('left_table')
            right_table = join_spec.get('right_table')
            left_on = join_spec.get('left_on')
            right_on = join_spec.get('right_on', left_on)

            # Check if tables exist (skip 'result' as it's a special placeholder)
            if left_table != 'result' and left_table not in all_columns:
                errors.append(f"Join {i+1}: 左表 '{left_table}' 不存在")

            if right_table not in all_columns:
                errors.append(f"Join {i+1}: 右表 '{right_table}' 不存在")

            # Check if join columns exist
            if left_table != 'result' and left_table in all_columns:
                if left_on not in all_columns[left_table]:
                    errors.append(f"Join {i+1}: 左表 '{left_table}' 中不存在列 '{left_on}'")

            if right_table in all_columns and right_on not in all_columns[right_table]:
                errors.append(f"Join {i+1}: 右表 '{right_table}' 中不存在列 '{right_on}'")

        # Check if target column will exist after joins
        target_column = data_info.get('target_column')
        if target_column:
            found = False
            for table_cols in all_columns.values():
                if target_column in table_cols:
                    found = True
                    break
            if not found:
                errors.append(f"目标列 '{target_column}' 在任何表中都不存在")

        return errors

    def validate_preferences(self, preferences: Dict[str, Any], available_columns: set) -> List[str]:
        """
        Validate preferences configuration

        Args:
            preferences: Generated preferences configuration
            available_columns: Set of available column names

        Returns:
            List of error messages (empty if valid)
        """
        errors = []

        # Validate feature engineering configurations
        for i, feature in enumerate(preferences.get('features', [])):
            # Skip if feature is not a dictionary (malformed)
            if not isinstance(feature, dict):
                errors.append(f"Feature {i+1}: 特征配置必须是字典类型,当前是 {type(feature).__name__}")
                continue

            feature_type = feature.get('type')

            if feature_type == 'aggregation':
                target_col = feature.get('target_col')
                group_by = feature.get('group_by', [])

                # Check if target column exists
                if target_col and target_col not in available_columns:
                    errors.append(
                        f"Feature {i+1}: aggregation的target_col '{target_col}' 不在可用列中. "
                        f"可用列: {sorted(available_columns)}"
                    )

                # Check if group_by columns exist and are not ID columns
                for col in group_by:
                    if col not in available_columns:
                        errors.append(
                            f"Feature {i+1}: aggregation的group_by列 '{col}' 不在可用列中"
                        )
                    elif col.endswith('_id') or col == 'id':
                        errors.append(
                            f"Feature {i+1}: 不应该使用ID列 '{col}' 作为group_by (ID列会在预处理时被删除)"
                        )

        return errors

    async def generate_data_info(self,
                                  data_path: str,
                                  task_description: str,
                                  file_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate data_info configuration using LLM with reflection

        Args:
            data_path: Path to data directory
            task_description: Natural language description of the task
            file_info: File information dictionary

        Returns:
            data_info dictionary
        """
        # Use reflection loop with retries
        for attempt in range(self.max_retries):
            if attempt > 0:
                print(f"\n🔄 尝试修正data_info配置 (第 {attempt + 1}/{self.max_retries} 次)...")

            # Create prompt for LLM
            prompt = f"""You are a data analysis expert. Please generate a data configuration based on the following information.

Task Description: {task_description}

Data File Information:
{json.dumps(file_info, ensure_ascii=False, indent=2)}

Please analyze these data files and generate a data_info configuration including:
1. Identify which tables should be joined together and on which columns
2. Determine the target column (target_column)
3. Generate table_specs configuration

Output Format Requirements (must be valid JSON):
{{
    "data_path": "{data_path}",
    "table_specs": [
        {{
            "filename": "filename.csv",
            "format": "csv",
            "table_name": "table_name",
            "encoding": "utf-8"
        }}
    ],
    "join_specs": [
        {{
            "left_table": "main_table_name",
            "right_table": "table_to_join_2",
            "left_on": "column_name",
            "right_on": "column_name",
            "how": "left"
        }},
        {{
            "left_table": "result",
            "right_table": "table_to_join_3",
            "left_on": "column_name",
            "right_on": "column_name",
            "how": "left"
        }}
    ],
    "target_column": "target_column_name"
}}

Important Notes:
- First join: use the main table name for left_table
- Second and subsequent joins: must use "result" for left_table (indicating use of previous join result)
- Only use column names that actually exist in the data files

Return only the JSON configuration without any additional explanatory text."""

            # Call LLM
            chat_history = ChatHistory()
            chat_history.add_user_message(prompt)

            response = await self.service.get_chat_message_content(
                chat_history=chat_history,
                settings=self.service.get_prompt_execution_settings_class()(
                    temperature=0.1,
                    max_tokens=2000
                )
            )

            # Parse response
            response_text = str(response).strip()

            # Extract JSON from response (handle cases where LLM adds explanation)
            try:
                # Try to find JSON in the response
                start_idx = response_text.find('{')
                end_idx = response_text.rfind('}') + 1
                if start_idx != -1 and end_idx > start_idx:
                    json_text = response_text[start_idx:end_idx]
                    data_info = json.loads(json_text)
                else:
                    data_info = json.loads(response_text)
            except json.JSONDecodeError as e:
                print(f"❌ JSON解析错误: {e}")
                if attempt < self.max_retries - 1:
                    print(f"将在下次尝试中修正...")
                    continue
                else:
                    print(f"Response: {response_text}")
                    raise

            # Validate the generated config
            validation_errors = self.validate_data_info(data_info, file_info)

            if not validation_errors:
                if attempt > 0:
                    print("✅ 配置验证通过!")
                return data_info

            # If validation failed, provide feedback for reflection
            print(f"❌ 配置验证失败,发现 {len(validation_errors)} 个错误:")
            for error in validation_errors:
                print(f"  - {error}")

            if attempt < self.max_retries - 1:
                # Add error feedback to chat history for reflection
                feedback_prompt = f"""
The previously generated configuration has the following errors:

{chr(10).join(f"{i+1}. {err}" for i, err in enumerate(validation_errors))}

Please correct the configuration based on these errors. Remember:
1. Only use actually existing table names and column names
2. Join columns must exist in their corresponding tables
3. Second and subsequent joins must use "result" as left_table

Please regenerate the correct configuration, returning only JSON format without any other explanations.
"""
                chat_history.add_assistant_message(json.dumps(data_info, ensure_ascii=False))
                chat_history.add_user_message(feedback_prompt)

                # Continue to next iteration for reflection
                continue
            else:
                print(f"⚠️ 已达到最大重试次数,使用最后一次生成的配置")
                return data_info

        # Should not reach here
        raise RuntimeError("Failed to generate valid data_info after retries")

    async def generate_preferences(self,
                                   task_description: str,
                                   data_info: Dict[str, Any],
                                   file_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate preferences configuration using LLM

        Args:
            task_description: Natural language description of the task
            data_info: Data information dictionary
            file_info: File information with actual column names

        Returns:
            preferences dictionary
        """
        # Extract all available columns from file_info
        available_columns = set()
        all_categorical_values = {}
        for file_data in file_info.values():
            # Skip if file_data is not a dictionary (e.g., error messages)
            if not isinstance(file_data, dict):
                continue
            if 'columns' in file_data:
                available_columns.update(file_data['columns'])
            if 'categorical_values' in file_data:
                all_categorical_values.update(file_data['categorical_values'])

        # Use reflection loop with retries
        for attempt in range(self.max_retries):
            if attempt > 0:
                print(f"\n🔄 尝试修正preferences配置 (第 {attempt + 1}/{self.max_retries} 次)...")

            # Get max_iterations from config
            max_iterations = 3  # default value
            if self.config is not None:
                max_iterations = self.config.get('workflow.max_iterations', 3)

            # Build categorical values info for prompt
            categorical_info = ""
            if all_categorical_values:
                categorical_info = "\n\nCategorical Columns and Their Unique Values:\n"
                categorical_info += json.dumps(all_categorical_values, ensure_ascii=False, indent=2)

            prompt = f"""You are a machine learning expert. Please generate model training preference configurations based on the following task.

Task Description: {task_description}

Data Information:
{json.dumps(data_info, ensure_ascii=False, indent=2)}

Available Column Names List:
{json.dumps(list(available_columns), ensure_ascii=False, indent=2)}
{categorical_info}

Please generate a preferences configuration including:
1. Appropriate model type (model_type): such as lightgbm, xgboost, random_forest, etc.
2. Model parameters (model_params)
3. Performance thresholds (thresholds): f1_score, recall, precision
4. Missing value handling strategy (missing_values)
5. Feature engineering configuration (features)
6. **IMPORTANT**: Categorical encoding configuration (encoding) - for each categorical column, specify how to encode it

CRITICAL Important Rules for Categorical Encoding:

Available Encoding Methods:
1. **label**: Label encoding (categorical -> integer)
   - Use for: Low-medium cardinality unordered features (< 50 unique values)
   - Good for: Tree-based models (LightGBM, XGBoost, RandomForest)
   - Example: job, city, product_type

2. **ordinal**: Ordinal encoding with custom order (preserve semantic ordering)
   - Use for: Categorical columns with natural ordering
   - The "order" array must list values from LOWEST to HIGHEST semantic meaning
   - Examples: education levels, time periods, ratings, yes/no/unknown columns
   - Example orderings:
     * education: ["unknown", "illiterate", "basic.4y", "basic.6y", "basic.9y", "high.school", "university.degree"]
     * month: ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
     * day_of_week: ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
     * yes/no/unknown: ["unknown", "no", "yes"]

3. **onehot**: One-hot encoding (categorical -> binary columns)
   - Use for: Very low cardinality features (2-10 unique values) with linear models
   - Good for: Linear models, neural networks
   - Not recommended for: High cardinality features (causes dimension explosion)
   - Example: gender, binary flags

4. **word2vec**: Word2Vec embedding for categorical values
   - Use for: Medium-high cardinality features (10-1000 unique values) that may have semantic relationships
   - Creates dense vector representation (default 10 dimensions)
   - Good for: Job titles, product categories, locations, occupations
   - Parameters: vector_size (default 10), window (default 3), epochs (default 10)
   - Example config:
     {{
       "method": "word2vec",
       "vector_size": 10,
       "window": 3,
       "min_count": 1,
       "epochs": 15
     }}

5. **word2vec_sum**: Word2Vec with aggregation for multi-value columns
   - Use for: Multi-value fields (like "Python,Java,SQL" or "sports,music,reading")
   - Aggregates multiple embeddings using sum or mean
   - Parameters: separator (default ','), aggregation ('sum' or 'mean'), vector_size
   - Example config:
     {{
       "method": "word2vec_sum",
       "separator": ",",
       "aggregation": "mean",
       "vector_size": 20
     }}

6. **word2vec_pca**: Word2Vec with PCA dimensionality reduction
   - Use for: Very high cardinality features (> 1000 unique values)
   - First creates high-dimensional embeddings, then reduces with PCA
   - Good for: Postal codes, product IDs, user IDs
   - Parameters: vector_size (default 50), n_components (default 10)
   - Example config:
     {{
       "method": "word2vec_pca",
       "vector_size": 50,
       "n_components": 10
     }}

Selection Guide by Cardinality:
- 2-10 unique values: label or onehot
- 10-50 unique values: label or word2vec (word2vec if semantic relationships exist)
- 50-1000 unique values: word2vec
- > 1000 unique values: word2vec_pca

Selection Guide by Feature Type:
- Ordered categories (education, time): ordinal
- Unordered, low cardinality (job, marital): label or word2vec
- Semantic relationships (occupation, location): word2vec
- Multi-value fields (tags, skills): word2vec_sum
- Very high cardinality (IDs): word2vec_pca

IMPORTANT: Use the actual values from the "Categorical Columns and Their Unique Values" section above when creating ordinal encodings

Output Format Requirements (must be valid JSON):
{{{{
    "model_type": "lightgbm",
    "model_params": {{{{
        "n_estimators": 100,
        "learning_rate": 0.05,
        "max_depth": 7,
        "num_leaves": 31
    }}}},
    "thresholds": {{{{
        "f1_score": 0.85,
        "recall": 0.80,
        "precision": 0.80
    }}}},
    "output_path": "./output",
    "output_filename": "predictions.csv",
    "max_iterations": {max_iterations},
    "missing_values": {{{{
        "strategy": "mean",
        "column_strategies": {{{{}}}}
    }}}},
    "encoding": {{{{
        "column_encodings": {{{{
            "education": {{{{
                "method": "ordinal",
                "order": ["unknown", "illiterate", "basic.4y", "basic.6y", "basic.9y", "high.school", "university.degree", "professional.course"]
            }}}},
            "job": {{{{
                "method": "word2vec",
                "vector_size": 10,
                "window": 3,
                "min_count": 1,
                "epochs": 15
            }}}},
            "marital": {{{{
                "method": "label"
            }}}},
            "month": {{{{
                "method": "ordinal",
                "order": ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
            }}}}
        }}}}
    }}}},
    "features": [],
    "feature_selection": {{{{
        "method": "k_best",
        "params": {{{{"k": 20}}}}
    }}}}
}}}}

IMPORTANT Notes:
- In features configuration, you can ONLY use column names from the "Available Column Names List" above
- DO NOT use ID columns (ending with _id) in aggregation's group_by
- If unsure whether feature engineering is needed, set features to an empty array []
- For encoding, analyze each categorical column's values and determine if there's a natural order

Return only the JSON configuration without any additional explanatory text."""

            # Call LLM
            chat_history = ChatHistory()
            chat_history.add_user_message(prompt)

            response = await self.service.get_chat_message_content(
                chat_history=chat_history,
                settings=self.service.get_prompt_execution_settings_class()(
                    temperature=0.1,
                    max_tokens=3000
                )
            )

            # Parse response
            response_text = str(response).strip()

            # Extract JSON from response
            try:
                start_idx = response_text.find('{')
                end_idx = response_text.rfind('}') + 1
                if start_idx != -1 and end_idx > start_idx:
                    json_text = response_text[start_idx:end_idx]
                    preferences = json.loads(json_text)
                else:
                    preferences = json.loads(response_text)
            except json.JSONDecodeError as e:
                print(f"❌ JSON解析错误: {e}")
                if attempt < self.max_retries - 1:
                    print(f"将在下次尝试中修正...")
                    continue
                else:
                    print(f"Response: {response_text}")
                    raise

            # Validate the generated config
            validation_errors = self.validate_preferences(preferences, available_columns)

            if not validation_errors:
                if attempt > 0:
                    print("✅ 配置验证通过!")
                return preferences

            # If validation failed, provide feedback for reflection
            print(f"❌ 配置验证失败,发现 {len(validation_errors)} 个错误:")
            for error in validation_errors:
                print(f"  - {error}")

            if attempt < self.max_retries - 1:
                # Add error feedback to chat history for reflection
                feedback_prompt = f"""
The previously generated configuration has the following errors:

{chr(10).join(f"{i+1}. {err}" for i, err in enumerate(validation_errors))}

Available Column Names List:
{json.dumps(sorted(available_columns), ensure_ascii=False, indent=2)}

Please correct the configuration based on these errors. Remember:
1. You can ONLY use the column names listed above
2. DO NOT use any column names not in the list
3. If unsure, you can set features to an empty array []

Please regenerate the correct configuration, returning only JSON format without any other explanations.
"""
                chat_history.add_assistant_message(json.dumps(preferences, ensure_ascii=False))
                chat_history.add_user_message(feedback_prompt)

                # Continue to next iteration for reflection
                continue
            else:
                print(f"⚠️ 已达到最大重试次数,使用最后一次生成的配置")
                return preferences

        # Should not reach here
        raise RuntimeError("Failed to generate valid preferences after retries")

    async def auto_generate_config(self,
                                   data_path: str,
                                   task_description: str) -> tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Automatically generate both data_info and preferences

        Args:
            data_path: Path to data directory
            task_description: Natural language description of the task

        Returns:
            Tuple of (data_info, preferences)
        """
        print(f"分析数据目录: {data_path}")

        # Analyze files first to get column information
        file_info = self.analyze_csv_files(data_path)

        print("\n生成data_info配置...")
        data_info = await self.generate_data_info(data_path, task_description, file_info)

        print("\n✅ 生成data_info配置成功")
        print(json.dumps(data_info, ensure_ascii=False, indent=2))

        print("\n生成preferences配置...")
        preferences = await self.generate_preferences(task_description, data_info, file_info)

        print("\n✅ 生成preferences配置成功")
        print(json.dumps(preferences, ensure_ascii=False, indent=2))

        return data_info, preferences
