"""Generate test datasets for different scenarios"""
import pandas as pd
import numpy as np
from pathlib import Path

# Set random seed for reproducibility
np.random.seed(42)

def generate_customer_churn_data(n_samples=200):
    """
    任务1: 客户流失预测
    预测电信/SaaS客户是否会流失
    """
    print("生成任务1: 客户流失预测数据...")

    # Customer profile
    customer_ids = [f'C{i:04d}' for i in range(1, n_samples + 1)]
    ages = np.random.randint(18, 70, n_samples)
    genders = np.random.choice(['M', 'F'], n_samples)
    tenure_months = np.random.randint(1, 72, n_samples)
    monthly_spend = np.random.uniform(20, 300, n_samples).round(2)
    contract_types = np.random.choice(['monthly', 'quarterly', 'annual'], n_samples, p=[0.5, 0.3, 0.2])
    payment_methods = np.random.choice(['credit_card', 'bank_transfer', 'paypal'], n_samples, p=[0.5, 0.3, 0.2])
    support_calls = np.random.poisson(3, n_samples)

    customer_profile = pd.DataFrame({
        'customer_id': customer_ids,
        'age': ages,
        'gender': genders,
        'tenure_months': tenure_months,
        'monthly_spend': monthly_spend,
        'contract_type': contract_types,
        'payment_method': payment_methods,
        'support_calls': support_calls
    })

    # Usage history
    data_usage_gb = np.random.uniform(1, 100, n_samples).round(2)
    call_minutes = np.random.randint(50, 1000, n_samples)
    sms_count = np.random.randint(10, 300, n_samples)
    last_login_days = np.random.randint(0, 60, n_samples)
    feature_usage_score = np.random.uniform(1, 10, n_samples).round(1)

    usage_history = pd.DataFrame({
        'customer_id': customer_ids,
        'data_usage_gb': data_usage_gb,
        'call_minutes': call_minutes,
        'sms_count': sms_count,
        'last_login_days': last_login_days,
        'feature_usage_score': feature_usage_score
    })

    # Labels - 流失概率基于多个因素
    churn_prob = (
        (support_calls > 5) * 0.3 +
        (last_login_days > 30) * 0.3 +
        (tenure_months < 6) * 0.2 +
        (feature_usage_score < 5) * 0.2
    )
    churned = (churn_prob + np.random.uniform(-0.2, 0.2, n_samples) > 0.5).astype(int)
    churn_risk_score = np.clip(churn_prob + np.random.uniform(-0.1, 0.1, n_samples), 0, 1).round(2)
    days_to_churn = np.where(churned == 1, np.random.randint(1, 30, n_samples), 0)

    churn_labels = pd.DataFrame({
        'customer_id': customer_ids,
        'churned': churned,
        'churn_risk_score': churn_risk_score,
        'days_to_churn': days_to_churn
    })

    # Save
    output_dir = Path('data/customer_churn')
    output_dir.mkdir(parents=True, exist_ok=True)

    customer_profile.to_csv(output_dir / 'customer_profile.csv', index=False)
    usage_history.to_csv(output_dir / 'usage_history.csv', index=False)
    churn_labels.to_csv(output_dir / 'churn_labels.csv', index=False)

    print(f"  ✓ 生成 {n_samples} 条客户数据")
    print(f"  ✓ 流失率: {churned.mean():.1%}")
    return output_dir


def generate_credit_risk_data(n_samples=200):
    """
    任务2: 信用风险评估
    预测贷款申请人的违约风险
    """
    print("\n生成任务2: 信用风险评估数据...")

    # Applicant info
    applicant_ids = [f'A{i:04d}' for i in range(1, n_samples + 1)]
    ages = np.random.randint(22, 65, n_samples)
    annual_income = np.random.uniform(20000, 150000, n_samples).round(2)
    employment_years = np.random.randint(0, 30, n_samples)
    education_level = np.random.choice(['high_school', 'bachelor', 'master', 'phd'], n_samples, p=[0.3, 0.4, 0.2, 0.1])
    marital_status = np.random.choice(['single', 'married', 'divorced'], n_samples, p=[0.4, 0.5, 0.1])
    num_dependents = np.random.randint(0, 5, n_samples)

    applicant_info = pd.DataFrame({
        'applicant_id': applicant_ids,
        'age': ages,
        'annual_income': annual_income,
        'employment_years': employment_years,
        'education_level': education_level,
        'marital_status': marital_status,
        'num_dependents': num_dependents
    })

    # Credit history
    credit_score = np.random.randint(300, 850, n_samples)
    num_credit_cards = np.random.randint(1, 10, n_samples)
    total_credit_limit = np.random.uniform(5000, 100000, n_samples).round(2)
    credit_utilization = np.random.uniform(0.1, 0.9, n_samples).round(2)
    num_late_payments = np.random.poisson(2, n_samples)
    num_credit_inquiries = np.random.poisson(3, n_samples)
    bankruptcy_history = np.random.choice([0, 1], n_samples, p=[0.95, 0.05])

    credit_history = pd.DataFrame({
        'applicant_id': applicant_ids,
        'credit_score': credit_score,
        'num_credit_cards': num_credit_cards,
        'total_credit_limit': total_credit_limit,
        'credit_utilization': credit_utilization,
        'num_late_payments': num_late_payments,
        'num_credit_inquiries': num_credit_inquiries,
        'bankruptcy_history': bankruptcy_history
    })

    # Loan application
    loan_amount = np.random.uniform(5000, 50000, n_samples).round(2)
    loan_term_months = np.random.choice([12, 24, 36, 48, 60], n_samples)
    loan_purpose = np.random.choice(['home', 'car', 'education', 'business', 'other'], n_samples)
    debt_to_income_ratio = np.random.uniform(0.1, 0.6, n_samples).round(2)

    loan_application = pd.DataFrame({
        'applicant_id': applicant_ids,
        'loan_amount': loan_amount,
        'loan_term_months': loan_term_months,
        'loan_purpose': loan_purpose,
        'debt_to_income_ratio': debt_to_income_ratio
    })

    # Labels - 违约概率基于多个因素
    default_prob = (
        (credit_score < 600) * 0.3 +
        (num_late_payments > 3) * 0.2 +
        (credit_utilization > 0.7) * 0.15 +
        (debt_to_income_ratio > 0.4) * 0.15 +
        (bankruptcy_history == 1) * 0.2
    )
    default = (default_prob + np.random.uniform(-0.2, 0.2, n_samples) > 0.4).astype(int)
    risk_score = np.clip(default_prob + np.random.uniform(-0.1, 0.1, n_samples), 0, 1).round(2)
    approved = (default_prob < 0.5).astype(int)

    risk_labels = pd.DataFrame({
        'applicant_id': applicant_ids,
        'default': default,
        'risk_score': risk_score,
        'loan_approved': approved
    })

    # Save
    output_dir = Path('data/credit_risk')
    output_dir.mkdir(parents=True, exist_ok=True)

    applicant_info.to_csv(output_dir / 'applicant_info.csv', index=False)
    credit_history.to_csv(output_dir / 'credit_history.csv', index=False)
    loan_application.to_csv(output_dir / 'loan_application.csv', index=False)
    risk_labels.to_csv(output_dir / 'risk_labels.csv', index=False)

    print(f"  ✓ 生成 {n_samples} 条贷款申请数据")
    print(f"  ✓ 违约率: {default.mean():.1%}")
    print(f"  ✓ 批准率: {approved.mean():.1%}")
    return output_dir


def generate_equipment_failure_data(n_samples=200):
    """
    任务3: 设备故障预测
    预测工业设备是否会在未来发生故障
    """
    print("\n生成任务3: 设备故障预测数据...")

    # Equipment info
    equipment_ids = [f'E{i:04d}' for i in range(1, n_samples + 1)]
    equipment_types = np.random.choice(['pump', 'motor', 'compressor', 'turbine', 'generator'], n_samples)
    manufacturer = np.random.choice(['ManufacturerA', 'ManufacturerB', 'ManufacturerC'], n_samples)
    install_date_days = np.random.randint(30, 3650, n_samples)  # 1个月到10年
    maintenance_frequency_days = np.random.choice([30, 60, 90, 180], n_samples)
    last_maintenance_days = np.random.randint(0, 200, n_samples)
    warranty_months = np.random.choice([12, 24, 36, 60], n_samples)

    equipment_info = pd.DataFrame({
        'equipment_id': equipment_ids,
        'equipment_type': equipment_types,
        'manufacturer': manufacturer,
        'install_date_days': install_date_days,
        'maintenance_frequency_days': maintenance_frequency_days,
        'last_maintenance_days': last_maintenance_days,
        'warranty_months': warranty_months
    })

    # Sensor readings
    temperature_avg = np.random.uniform(20, 90, n_samples).round(1)
    temperature_std = np.random.uniform(1, 15, n_samples).round(1)
    vibration_level = np.random.uniform(0, 10, n_samples).round(2)
    pressure_reading = np.random.uniform(50, 150, n_samples).round(1)
    power_consumption = np.random.uniform(100, 500, n_samples).round(1)
    noise_level_db = np.random.uniform(40, 90, n_samples).round(1)
    runtime_hours = np.random.uniform(1000, 50000, n_samples).round(0)

    sensor_readings = pd.DataFrame({
        'equipment_id': equipment_ids,
        'temperature_avg': temperature_avg,
        'temperature_std': temperature_std,
        'vibration_level': vibration_level,
        'pressure_reading': pressure_reading,
        'power_consumption': power_consumption,
        'noise_level_db': noise_level_db,
        'runtime_hours': runtime_hours
    })

    # Maintenance history
    num_repairs = np.random.poisson(3, n_samples)
    num_alerts = np.random.poisson(5, n_samples)
    downtime_hours = np.random.uniform(0, 100, n_samples).round(1)
    maintenance_cost = np.random.uniform(500, 10000, n_samples).round(2)

    maintenance_history = pd.DataFrame({
        'equipment_id': equipment_ids,
        'num_repairs': num_repairs,
        'num_alerts': num_alerts,
        'downtime_hours': downtime_hours,
        'maintenance_cost': maintenance_cost
    })

    # Labels - 故障概率基于多个因素
    failure_prob = (
        (temperature_avg > 80) * 0.2 +
        (vibration_level > 7) * 0.25 +
        (last_maintenance_days > 150) * 0.2 +
        (runtime_hours > 40000) * 0.15 +
        (num_repairs > 5) * 0.2
    )
    will_fail = (failure_prob + np.random.uniform(-0.2, 0.2, n_samples) > 0.5).astype(int)
    failure_risk_score = np.clip(failure_prob + np.random.uniform(-0.1, 0.1, n_samples), 0, 1).round(2)
    days_to_failure = np.where(will_fail == 1, np.random.randint(1, 60, n_samples), 0)

    failure_labels = pd.DataFrame({
        'equipment_id': equipment_ids,
        'will_fail': will_fail,
        'failure_risk_score': failure_risk_score,
        'days_to_failure': days_to_failure
    })

    # Save
    output_dir = Path('data/equipment_failure')
    output_dir.mkdir(parents=True, exist_ok=True)

    equipment_info.to_csv(output_dir / 'equipment_info.csv', index=False)
    sensor_readings.to_csv(output_dir / 'sensor_readings.csv', index=False)
    maintenance_history.to_csv(output_dir / 'maintenance_history.csv', index=False)
    failure_labels.to_csv(output_dir / 'failure_labels.csv', index=False)

    print(f"  ✓ 生成 {n_samples} 条设备数据")
    print(f"  ✓ 故障率: {will_fail.mean():.1%}")
    return output_dir


def main():
    """Generate all test datasets"""
    print("="*60)
    print("生成测试数据集 - Agent泛用性测试")
    print("="*60)

    # Generate datasets
    dir1 = generate_customer_churn_data(n_samples=200)
    dir2 = generate_credit_risk_data(n_samples=200)
    dir3 = generate_equipment_failure_data(n_samples=200)

    print("\n" + "="*60)
    print("数据生成完成!")
    print("="*60)

    # Summary
    print("\n📊 生成的数据集:")
    print(f"\n1. 客户流失预测 (Customer Churn)")
    print(f"   路径: {dir1}")
    print(f"   任务: python auto_agent.py '预测客户流失' --data-path {dir1}")

    print(f"\n2. 信用风险评估 (Credit Risk)")
    print(f"   路径: {dir2}")
    print(f"   任务: python auto_agent.py '预测贷款违约风险' --data-path {dir2}")

    print(f"\n3. 设备故障预测 (Equipment Failure)")
    print(f"   路径: {dir3}")
    print(f"   任务: python auto_agent.py '预测设备故障' --data-path {dir3}")

    print("\n" + "="*60)
    print("✅ 3个不同场景的数据集已生成,可以开始测试Agent的泛用性!")
    print("="*60)


if __name__ == '__main__':
    main()
