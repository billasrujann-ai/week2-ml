import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
n = 200

signup_dates = pd.to_datetime('2023-01-01') + pd.to_timedelta(
    rng.integers(0, 540, size=n), unit='D'
)
days_since_signup = rng.integers(10, 540, size=n)
last_purchase_dates = signup_dates + pd.to_timedelta(
    np.minimum(days_since_signup, rng.integers(1, 500, size=n)), unit='D'
)
visits = rng.integers(1, 35, size=n)
total_spend = rng.lognormal(mean=7.2, sigma=1.1, size=n).round(2)

reference_date = pd.Timestamp('2026-12-23')
days_since_last_purchase = (reference_date - last_purchase_dates).days

churn_prob = 1 / (
    1
    + np.exp(
        -(
            -1.4
            + 0.012 * days_since_last_purchase
            - 0.08 * visits
            - 0.00015 * total_spend
        )
    )
)
churned = rng.binomial(1, np.clip(churn_prob, 0.05, 0.95))

df = pd.DataFrame({
    'signup_date': signup_dates,
    'last_purchase_date': last_purchase_dates,
    'total_spend': total_spend,
    'visits': visits,
    'churned': churned,
})

df['signup_year'] = df['signup_date'].dt.year
df['signup_month'] = df['signup_date'].dt.month
df['signup_weekday'] = df['signup_date'].dt.day_of_week
df['days_since_last_purchase'] = (reference_date - df['last_purchase_date']).dt.days
df['spend_per_visit'] = df['total_spend'] / df['visits']
df['log_total_spend'] = np.log1p(df['total_spend'])

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].hist(df['total_spend'], bins=25, edgecolor='black')
axes[0].set_title('Before log1p: total_spend')
axes[0].set_xlabel('total_spend')
axes[0].set_ylabel('Count')

axes[1].hist(df['log_total_spend'], bins=25, edgecolor='black')
axes[1].set_title('After log1p: log_total_spend')
axes[1].set_xlabel('log1p(total_spend)')
axes[1].set_ylabel('Count')

plt.tight_layout()
plt.savefig('day3/total_spend_log1p_comparison.png', dpi=150)
plt.close()

feature_cols = [
    'signup_year',
    'signup_month',
    'signup_weekday',
    'days_since_last_purchase',
    'spend_per_visit',
    'log_total_spend',
]

corr_table = (
    df[feature_cols + ['churned']]
    .corr()['churned']
    .drop('churned')
    .sort_values(key=lambda s: s.abs(), ascending=False)
    .to_frame(name='corr_with_churned')
)

print("=== Feature Correlation Table with churned ===")
print(corr_table.round(4))
print("\nSaved plot: day3/total_spend_log1p_comparison.png")
print(
    "\nMost useful feature note:\n"
    "days_since_last_purchase shows the strongest recency signal for churn because "
    "customers who have not ordered recently are far more likely to leave. "
    "spend_per_visit adds useful unit-value context beyond raw visits, while "
    "log_total_spend stabilizes right-skewed spend for linear models."
)
