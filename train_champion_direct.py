"""直接使用冠军参数训练单个模型（不使用Agent工作流）"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import lightgbm as lgb
import pickle

print("\n" + "="*70)
print("使用冠军方案参数直接训练模型")
print("="*70 + "\n")

# 1. 加载数据
print("步骤 1: 加载数据...")
data_path = Path("data/split_tables_complex")

# 加载所有表
tables = {}
for csv_file in data_path.glob("*.csv"):
    tables[csv_file.stem] = pd.read_csv(csv_file)
    print(f"  加载 {csv_file.name}: {len(tables[csv_file.stem])} 行")

# 2. 合并表
print("\n步骤 2: 合并表...")
df = tables['campaign_history'].copy()
for table_name in ['client_financials', 'client_demographics', 'target_label',
                   'macro_monthly', 'campaign_current', 'macro_quarterly', 'macro_daily']:
    df = df.merge(tables[table_name], on='client_id', how='left')
    print(f"  合并 {table_name}: {len(df)} 行")

print(f"\n合并后数据: {df.shape}")
print(f"目标列分布:\n{df['subscribe'].value_counts()}")

# 3. 数据编码（完全按照冠军方案）
print("\n步骤 3: 数据编码...")

# Label encoding for job, marital, contact
from sklearn.preprocessing import LabelEncoder

df['job'] = LabelEncoder().fit_transform(df['job'])
df['contact'] = LabelEncoder().fit_transform(df['contact'])

# Ordinal encoding (按照冠军方案的映射，只编码存在的列)
df['marital'] = df['marital'].map({'unknown': 0, 'single': 1, 'married': 2, 'divorced': 3})

# education 列不存在于此数据集
if 'education' in df.columns:
    df['education'] = df['education'].map({
        'unknown': 0, 'illiterate': 1, 'basic.4y': 2, 'basic.6y': 3,
        'basic.9y': 4, 'high.school': 5, 'university.degree': 6, 'professional.course': 7
    })

df['housing'] = df['housing'].map({'unknown': 0, 'no': 1, 'yes': 2})

# loan 列不存在于此数据集
if 'loan' in df.columns:
    df['loan'] = df['loan'].map({'unknown': 0, 'no': 1, 'yes': 2})

df['day_of_week'] = df['day_of_week'].map({'mon': 0, 'tue': 1, 'wed': 2, 'thu': 3, 'fri': 4})
df['poutcome'] = df['poutcome'].map({'nonexistent': 0, 'failure': 1, 'success': 2})
df['default'] = df['default'].map({'unknown': 0, 'no': 1, 'yes': 2})
df['month'] = df['month'].map({
    'mar': 3, 'apr': 4, 'may': 5, 'jun': 6, 'jul': 7, 'aug': 8,
    'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12
})

# Target encoding
df['subscribe'] = df['subscribe'].map({'no': 0, 'yes': 1})

print("编码完成")
print(f"数据类型:\n{df.dtypes}")

# 4. 准备训练数据
print("\n步骤 4: 准备训练数据...")

# 删除 client_id
if 'client_id' in df.columns:
    df = df.drop('client_id', axis=1)

# 分离特征和标签
X = df.drop('subscribe', axis=1)
y = df['subscribe']

print(f"特征数量: {X.shape[1]}")
print(f"样本数量: {len(X)}")
print(f"正类比例: {y.mean():.2%}")

# 划分训练集和验证集
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n训练集: {len(X_train)} 样本")
print(f"验证集: {len(X_val)} 样本")

# 5. 训练模型（使用冠军参数）
print("\n步骤 5: 训练 LightGBM 模型（冠军参数）...")
print("参数配置:")
champion_params = {
    'num_leaves': 31,           # 2**5-1
    'reg_alpha': 0.25,
    'reg_lambda': 0.25,
    'max_depth': -1,
    'learning_rate': 0.005,
    'min_child_samples': 3,
    'n_estimators': 2000,
    'subsample': 1.0,
    'colsample_bytree': 1.0,
    'objective': 'binary',
    'random_state': 2022,
    'verbose': -1
}

for k, v in champion_params.items():
    print(f"  {k}: {v}")

model = lgb.LGBMClassifier(**champion_params)
model.fit(X_train, y_train)

print("\n模型训练完成！")

# 6. 评估模型
print("\n步骤 6: 评估模型...")

# 在验证集上预测
y_pred = model.predict(X_val)
y_pred_proba = model.predict_proba(X_val)[:, 1]

# 计算指标
metrics = {
    'accuracy': accuracy_score(y_val, y_pred),
    'precision': precision_score(y_val, y_pred),
    'recall': recall_score(y_val, y_pred),
    'f1_score': f1_score(y_val, y_pred),
    'roc_auc': roc_auc_score(y_val, y_pred_proba)
}

print("\n验证集性能:")
print("="*50)
for metric, value in metrics.items():
    print(f"  {metric:12s}: {value:.4f}")
print("="*50)

# 7. 生成预测
print("\n步骤 7: 生成预测...")

# 在全部数据上预测
y_pred_all = model.predict(X)
y_pred_proba_all = model.predict_proba(X)

# 创建预测结果
result_df = df.copy()
result_df['prediction'] = y_pred_all
result_df['prediction_proba'] = y_pred_proba_all[:, 1]
result_df['prediction_proba_0'] = y_pred_proba_all[:, 0]

# 保存结果
output_file = "output/predictions_champion_direct.csv"
result_df.to_csv(output_file, index=False)
print(f"预测结果已保存: {output_file}")

# 保存模型
model_file = "output/model_champion_direct.pkl"
with open(model_file, 'wb') as f:
    pickle.dump(model, f)
print(f"模型已保存: {model_file}")

# 8. 特征重要性
print("\n步骤 8: 特征重要性（Top 10）...")
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print(feature_importance.head(10).to_string(index=False))

print("\n" + "="*70)
print("完成！")
print("="*70)
