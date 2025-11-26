"""
生成测试数据集 - 用于测试Agent的泛用性

使用方法:
    python data/generate_datasets.py

生成后测试:
    python auto_agent.py "预测客户流失" --data-path data/customer_churn
    python auto_agent.py "预测贷款违约风险" --data-path data/credit_risk
    python auto_agent.py "预测设备故障" --data-path data/equipment_failure
"""
import pandas as pd
import numpy as np
from pathlib import Path

# 设置随机种子
np.random.seed(42)

def generate_customer_churn(n=200):
    """
    任务1: 客户流失预测
    场景: 电信/SaaS服务客户流失预测
    目标: 预测客户是否会在未来30天内流失
    """
    print("生成任务1: 客户流失预测...")

    customer_ids = [f'C{i:04d}' for i in range(1, n + 1)]

    # 客户档案
    customer_profile = pd.DataFrame({
        'customer_id': customer_ids,
        'age': np.random.randint(18, 70, n),
        'gender': np.random.choice(['M', 'F'], n),
        'tenure_months': np.random.randint(1, 72, n),
        'monthly_spend': np.random.uniform(20, 300, n).round(2),
        'contract_type': np.random.choice(['monthly', 'quarterly', 'annual'], n, p=[0.5, 0.3, 0.2]),
        'payment_method': np.random.choice(['credit_card', 'bank_transfer', 'paypal'], n, p=[0.5, 0.3, 0.2]),
        'support_calls': np.random.poisson(3, n)
    })

    # 使用情况
    usage_history = pd.DataFrame({
        'customer_id': customer_ids,
        'data_usage_gb': np.random.uniform(1, 100, n).round(2),
        'call_minutes': np.random.randint(50, 1000, n),
        'sms_count': np.random.randint(10, 300, n),
        'last_login_days': np.random.randint(0, 60, n),
        'feature_usage_score': np.random.uniform(1, 10, n).round(1)
    })

    # 标签 - 基于多因素计算流失概率
    churn_prob = (
        (customer_profile['support_calls'] > 5) * 0.3 +
        (usage_history['last_login_days'] > 30) * 0.3 +
        (customer_profile['tenure_months'] < 6) * 0.2 +
        (usage_history['feature_usage_score'] < 5) * 0.2
    )

    churn_labels = pd.DataFrame({
        'customer_id': customer_ids,
        'churned': (churn_prob + np.random.uniform(-0.2, 0.2, n) > 0.5).astype(int),
        'churn_risk_score': np.clip(churn_prob + np.random.uniform(-0.1, 0.1, n), 0, 1).round(2),
        'days_to_churn': np.where(
            (churn_prob + np.random.uniform(-0.2, 0.2, n) > 0.5),
            np.random.randint(1, 30, n),
            0
        )
    })

    # 保存
    output_dir = Path(__file__).parent / 'customer_churn'
    output_dir.mkdir(exist_ok=True)

    customer_profile.to_csv(output_dir / 'customer_profile.csv', index=False)
    usage_history.to_csv(output_dir / 'usage_history.csv', index=False)
    churn_labels.to_csv(output_dir / 'churn_labels.csv', index=False)

    print(f"  ✓ {n}条记录 | 流失率: {churn_labels['churned'].mean():.1%}")
    print(f"  ✓ 文件: {output_dir}/")
    return output_dir


def generate_credit_risk(n=200):
    """
    任务2: 信用风险评估
    场景: 贷款申请违约风险评估
    目标: 预测贷款申请人是否会违约
    """
    print("\n生成任务2: 信用风险评估...")

    applicant_ids = [f'A{i:04d}' for i in range(1, n + 1)]

    # 申请人信息
    applicant_info = pd.DataFrame({
        'applicant_id': applicant_ids,
        'age': np.random.randint(22, 65, n),
        'annual_income': np.random.uniform(20000, 150000, n).round(2),
        'employment_years': np.random.randint(0, 30, n),
        'education_level': np.random.choice(['high_school', 'bachelor', 'master', 'phd'], n, p=[0.3, 0.4, 0.2, 0.1]),
        'marital_status': np.random.choice(['single', 'married', 'divorced'], n, p=[0.4, 0.5, 0.1]),
        'num_dependents': np.random.randint(0, 5, n)
    })

    # 信用历史
    credit_history = pd.DataFrame({
        'applicant_id': applicant_ids,
        'credit_score': np.random.randint(300, 850, n),
        'num_credit_cards': np.random.randint(1, 10, n),
        'total_credit_limit': np.random.uniform(5000, 100000, n).round(2),
        'credit_utilization': np.random.uniform(0.1, 0.9, n).round(2),
        'num_late_payments': np.random.poisson(2, n),
        'num_credit_inquiries': np.random.poisson(3, n),
        'bankruptcy_history': np.random.choice([0, 1], n, p=[0.95, 0.05])
    })

    # 贷款申请
    loan_application = pd.DataFrame({
        'applicant_id': applicant_ids,
        'loan_amount': np.random.uniform(5000, 50000, n).round(2),
        'loan_term_months': np.random.choice([12, 24, 36, 48, 60], n),
        'loan_purpose': np.random.choice(['home', 'car', 'education', 'business', 'other'], n),
        'debt_to_income_ratio': np.random.uniform(0.1, 0.6, n).round(2)
    })

    # 标签 - 基于多因素计算违约概率
    default_prob = (
        (credit_history['credit_score'] < 600) * 0.3 +
        (credit_history['num_late_payments'] > 3) * 0.2 +
        (credit_history['credit_utilization'] > 0.7) * 0.15 +
        (loan_application['debt_to_income_ratio'] > 0.4) * 0.15 +
        (credit_history['bankruptcy_history'] == 1) * 0.2
    )

    risk_labels = pd.DataFrame({
        'applicant_id': applicant_ids,
        'default': (default_prob + np.random.uniform(-0.2, 0.2, n) > 0.4).astype(int),
        'risk_score': np.clip(default_prob + np.random.uniform(-0.1, 0.1, n), 0, 1).round(2),
        'loan_approved': (default_prob < 0.5).astype(int)
    })

    # 保存
    output_dir = Path(__file__).parent / 'credit_risk'
    output_dir.mkdir(exist_ok=True)

    applicant_info.to_csv(output_dir / 'applicant_info.csv', index=False)
    credit_history.to_csv(output_dir / 'credit_history.csv', index=False)
    loan_application.to_csv(output_dir / 'loan_application.csv', index=False)
    risk_labels.to_csv(output_dir / 'risk_labels.csv', index=False)

    print(f"  ✓ {n}条记录 | 违约率: {risk_labels['default'].mean():.1%} | 批准率: {risk_labels['loan_approved'].mean():.1%}")
    print(f"  ✓ 文件: {output_dir}/")
    return output_dir


def generate_equipment_failure(n=200):
    """
    任务3: 设备故障预测
    场景: 工业设备预测性维护
    目标: 预测设备是否会在未来60天内故障
    """
    print("\n生成任务3: 设备故障预测...")

    equipment_ids = [f'E{i:04d}' for i in range(1, n + 1)]

    # 设备信息
    equipment_info = pd.DataFrame({
        'equipment_id': equipment_ids,
        'equipment_type': np.random.choice(['pump', 'motor', 'compressor', 'turbine', 'generator'], n),
        'manufacturer': np.random.choice(['ManufacturerA', 'ManufacturerB', 'ManufacturerC'], n),
        'install_date_days': np.random.randint(30, 3650, n),
        'maintenance_frequency_days': np.random.choice([30, 60, 90, 180], n),
        'last_maintenance_days': np.random.randint(0, 200, n),
        'warranty_months': np.random.choice([12, 24, 36, 60], n)
    })

    # 传感器读数
    sensor_readings = pd.DataFrame({
        'equipment_id': equipment_ids,
        'temperature_avg': np.random.uniform(20, 90, n).round(1),
        'temperature_std': np.random.uniform(1, 15, n).round(1),
        'vibration_level': np.random.uniform(0, 10, n).round(2),
        'pressure_reading': np.random.uniform(50, 150, n).round(1),
        'power_consumption': np.random.uniform(100, 500, n).round(1),
        'noise_level_db': np.random.uniform(40, 90, n).round(1),
        'runtime_hours': np.random.uniform(1000, 50000, n).round(0)
    })

    # 维护历史
    maintenance_history = pd.DataFrame({
        'equipment_id': equipment_ids,
        'num_repairs': np.random.poisson(3, n),
        'num_alerts': np.random.poisson(5, n),
        'downtime_hours': np.random.uniform(0, 100, n).round(1),
        'maintenance_cost': np.random.uniform(500, 10000, n).round(2)
    })

    # 标签 - 基于多因素计算故障概率
    failure_prob = (
        (sensor_readings['temperature_avg'] > 80) * 0.2 +
        (sensor_readings['vibration_level'] > 7) * 0.25 +
        (equipment_info['last_maintenance_days'] > 150) * 0.2 +
        (sensor_readings['runtime_hours'] > 40000) * 0.15 +
        (maintenance_history['num_repairs'] > 5) * 0.2
    )

    failure_labels = pd.DataFrame({
        'equipment_id': equipment_ids,
        'will_fail': (failure_prob + np.random.uniform(-0.2, 0.2, n) > 0.5).astype(int),
        'failure_risk_score': np.clip(failure_prob + np.random.uniform(-0.1, 0.1, n), 0, 1).round(2),
        'days_to_failure': np.where(
            (failure_prob + np.random.uniform(-0.2, 0.2, n) > 0.5),
            np.random.randint(1, 60, n),
            0
        )
    })

    # 保存
    output_dir = Path(__file__).parent / 'equipment_failure'
    output_dir.mkdir(exist_ok=True)

    equipment_info.to_csv(output_dir / 'equipment_info.csv', index=False)
    sensor_readings.to_csv(output_dir / 'sensor_readings.csv', index=False)
    maintenance_history.to_csv(output_dir / 'maintenance_history.csv', index=False)
    failure_labels.to_csv(output_dir / 'failure_labels.csv', index=False)

    print(f"  ✓ {n}条记录 | 故障率: {failure_labels['will_fail'].mean():.1%}")
    print(f"  ✓ 文件: {output_dir}/")
    return output_dir


def main():
    print("="*70)
    print("Agent泛用性测试 - 数据集生成器")
    print("="*70)
    print("\n生成3个不同场景的数据集,每个200条记录...\n")

    # 生成数据集
    dir1 = generate_customer_churn(200)
    dir2 = generate_credit_risk(200)
    dir3 = generate_equipment_failure(200)

    print("\n" + "="*70)
    print("✅ 数据生成完成!")
    print("="*70)

    # 使用说明
    print("\n📖 使用方法:\n")

    print("1️⃣  客户流失预测 (Customer Churn Prediction)")
    print("   数据: 客户档案 + 使用历史 + 流失标签")
    print("   命令: python auto_agent.py '预测客户流失' --data-path data/customer_churn")

    print("\n2️⃣  信用风险评估 (Credit Risk Assessment)")
    print("   数据: 申请人信息 + 信用历史 + 贷款申请 + 风险标签")
    print("   命令: python auto_agent.py '预测贷款违约风险' --data-path data/credit_risk")

    print("\n3️⃣  设备故障预测 (Equipment Failure Prediction)")
    print("   数据: 设备信息 + 传感器读数 + 维护历史 + 故障标签")
    print("   命令: python auto_agent.py '预测设备故障' --data-path data/equipment_failure")

    print("\n" + "="*70)
    print("💡 提示: 你可以修改任务描述,测试Agent的理解能力!")
    print("="*70)


if __name__ == '__main__':
    main()
