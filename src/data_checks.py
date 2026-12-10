"""
data_checks.py  —  Week 1 data quality checks for PaySim fraud dataset
Run from the bfsi-week1 directory:  python src/data_checks.py
"""
import os
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')          # headless rendering — no display required
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import sqlite3

sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams.update({'figure.dpi': 110, 'axes.titlesize': 13, 'axes.labelsize': 11})

DATA_PATH      = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw',
                               'Banking_Finance_dataset.csv')
REPORTS_DIR    = os.path.join(os.path.dirname(__file__), '..', 'reports')
DB_PATH        = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed',
                               'bfsi_analysis.db')
PROCESSED_CSV  = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed',
                               'paysim_processed.csv')

os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)


def load_data(path):
    print(f"Loading data from {path} ...")
    df = pd.read_csv(path)
    print(f"  Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


def audit_basic(df):
    print("\n--- Schema ---")
    print(df.dtypes)

    print("\n--- Missing Values ---")
    missing = df.isnull().sum()
    pct = 100.0 * missing / len(df)
    miss_df = pd.DataFrame({'count': missing, 'pct': pct.round(4)})
    print(miss_df)

    print(f"\n--- Duplicates ---")
    dups = df.duplicated().sum()
    print(f"  Duplicate rows: {dups}")

    return miss_df, dups


def audit_target(df):
    counts = df['isFraud'].value_counts().sort_index()
    pct = 100.0 * counts / len(df)
    print("\n--- Class Balance (isFraud) ---")
    for label in [0, 1]:
        print(f"  {label} : {counts[label]:>10,}  ({pct[label]:.4f} %)")
    return counts, pct


def fraud_by_type(df):
    ft = df.groupby('type').agg(
        total=('isFraud', 'count'),
        fraud=('isFraud', 'sum')
    ).reset_index()
    ft['fraud_rate_pct'] = (100.0 * ft['fraud'] / ft['total']).round(4)
    ft = ft.sort_values('fraud_rate_pct', ascending=False)
    print("\n--- Fraud Rate by Type ---")
    print(ft.to_string(index=False))
    return ft


def describe_amounts(df):
    print("\n--- Amount by isFraud ---")
    print(df.groupby('isFraud')['amount'].describe().round(2).to_string())
    print("\n  Medians:")
    print(df.groupby('isFraud')['amount'].median().round(2))


def step_analysis(df):
    print(f"\n--- Step Range ---")
    print(f"  min={df['step'].min()}  max={df['step'].max()}  "
          f"distinct={df['step'].nunique()}")


def leakage_review(df):
    print("\n--- isFlaggedFraud vs isFraud ---")
    cross = df.groupby(['isFlaggedFraud', 'isFraud']).size().unstack(fill_value=0)
    print(cross)
    flagged = df['isFlaggedFraud'].sum()
    actual_fraud = df['isFraud'].sum()
    print(f"\n  isFlaggedFraud catches {flagged} of {actual_fraud:,} fraud cases")


# ── Charts ──────────────────────────────────────────────────────────────────

def chart_class_balance(counts, reports_dir):
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(['Genuine (0)', 'Fraud (1)'], counts.values,
                  color=['steelblue', 'firebrick'], width=0.5)
    ax.set_title('Target Class Distribution — isFraud')
    ax.set_ylabel('Number of Transactions')
    ax.set_xlabel('isFraud Label')
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.01,
                f'{int(bar.get_height()):,}',
                ha='center', va='bottom', fontsize=10)
    plt.tight_layout()
    out = os.path.join(reports_dir, 'fig_class_balance.png')
    plt.savefig(out, dpi=110)
    plt.close()
    print(f"  Saved: {out}")


def chart_type_counts(df, reports_dir):
    type_counts = df['type'].value_counts().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    type_counts.plot(kind='bar', ax=ax, color='steelblue', edgecolor='white')
    ax.set_title('Transaction Count by Type')
    ax.set_ylabel('Number of Transactions')
    ax.set_xlabel('Transaction Type')
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    plt.tight_layout()
    out = os.path.join(reports_dir, 'fig_type_counts.png')
    plt.savefig(out, dpi=110)
    plt.close()
    print(f"  Saved: {out}")


def chart_fraud_rate_by_type(ft, reports_dir):
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ['firebrick' if r > 0 else 'steelblue'
              for r in ft['fraud_rate_pct']]
    ax.bar(ft['type'], ft['fraud_rate_pct'], color=colors, edgecolor='white')
    ax.set_title('Fraud Rate (%) by Transaction Type')
    ax.set_ylabel('Fraud Rate (%)')
    ax.set_xlabel('Transaction Type')
    for i, (_, row) in enumerate(ft.iterrows()):
        if row['fraud_rate_pct'] > 0:
            ax.text(i, row['fraud_rate_pct'] + 0.01,
                    f"{row['fraud_rate_pct']:.3f}%", ha='center', fontsize=9)
    plt.tight_layout()
    out = os.path.join(reports_dir, 'fig_fraud_rate_by_type.png')
    plt.savefig(out, dpi=110)
    plt.close()
    print(f"  Saved: {out}")


def chart_amount_distribution(df, reports_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for label, color, ax_idx in [(0, 'steelblue', 0), (1, 'firebrick', 1)]:
        subset_log = np.log1p(df[df['isFraud'] == label]['amount'])
        axes[ax_idx].hist(subset_log, bins=60, color=color,
                          edgecolor='white', alpha=0.85)
        axes[ax_idx].set_title(
            f'Amount Distribution — isFraud={label} (log scale)')
        axes[ax_idx].set_xlabel('log(1 + amount)')
        axes[ax_idx].set_ylabel('Frequency')
        axes[ax_idx].yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
    plt.suptitle('Transaction Amount Distribution by Fraud Label', y=1.01)
    plt.tight_layout()
    out = os.path.join(reports_dir, 'fig_amount_distribution.png')
    plt.savefig(out, dpi=110, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out}")


def chart_amount_boxplot(df, reports_dir):
    fig, ax = plt.subplots(figsize=(6, 4))
    plot_data = [
        np.log1p(df[df['isFraud'] == 0]['amount'].values),
        np.log1p(df[df['isFraud'] == 1]['amount'].values)
    ]
    ax.boxplot(plot_data, labels=['Genuine (0)', 'Fraud (1)'],
               patch_artist=True,
               boxprops=dict(facecolor='lightblue'),
               medianprops=dict(color='firebrick', linewidth=2))
    ax.set_title('Amount Boxplot by Fraud Label (log scale)')
    ax.set_ylabel('log(1 + amount)')
    ax.set_xlabel('isFraud')
    plt.tight_layout()
    out = os.path.join(reports_dir, 'fig_amount_boxplot.png')
    plt.savefig(out, dpi=110)
    plt.close()
    print(f"  Saved: {out}")


def chart_step_analysis(df, reports_dir):
    df = df.copy()
    df['step_bucket'] = (df['step'] // 100) * 100
    step_summary = df.groupby('step_bucket').agg(
        total=('isFraud', 'count'),
        fraud=('isFraud', 'sum')
    ).reset_index()
    step_summary['fraud_rate_pct'] = (
        100.0 * step_summary['fraud'] / step_summary['total'])

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].bar(step_summary['step_bucket'], step_summary['total'],
                width=80, color='steelblue', edgecolor='white')
    axes[0].set_title('Total Transactions per Step Bucket')
    axes[0].set_ylabel('Transactions')
    axes[0].yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
    axes[1].bar(step_summary['step_bucket'], step_summary['fraud_rate_pct'],
                width=80, color='firebrick', edgecolor='white')
    axes[1].set_title('Fraud Rate (%) per Step Bucket')
    axes[1].set_ylabel('Fraud Rate (%)')
    axes[1].set_xlabel('Step Bucket (simulation time-index)')
    plt.suptitle('Transaction Volume and Fraud Rate by Simulation Step', y=1.01)
    plt.tight_layout()
    out = os.path.join(reports_dir, 'fig_step_analysis.png')
    plt.savefig(out, dpi=110, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out}")


def build_sqlite(df, db_path):
    sample = df.sample(n=50000, random_state=42)
    conn = sqlite3.connect(db_path)
    sample.to_sql('paysim_transactions', conn, if_exists='replace', index=False)
    # Run SQL checks
    q = pd.read_sql_query(
        "SELECT type, COUNT(*) AS total, SUM(isFraud) AS fraud,"
        " ROUND(100.0*SUM(isFraud)/COUNT(*),4) AS fraud_rate_pct"
        " FROM paysim_transactions GROUP BY type ORDER BY fraud_rate_pct DESC",
        conn)
    print("\n--- SQL: Fraud rate by type (50k sample) ---")
    print(q.to_string(index=False))
    conn.close()


def main():
    df = load_data(DATA_PATH)
    miss_df, dups = audit_basic(df)
    counts, pct = audit_target(df)
    ft = fraud_by_type(df)
    describe_amounts(df)
    step_analysis(df)
    leakage_review(df)

    print("\n--- Generating charts ---")
    chart_class_balance(counts, REPORTS_DIR)
    chart_type_counts(df, REPORTS_DIR)
    chart_fraud_rate_by_type(ft, REPORTS_DIR)
    chart_amount_distribution(df, REPORTS_DIR)
    chart_amount_boxplot(df, REPORTS_DIR)
    chart_step_analysis(df, REPORTS_DIR)

    print("\n--- Building SQLite database ---")
    build_sqlite(df, DB_PATH)

    print("\n--- Saving processed CSV ---")
    df.to_csv(PROCESSED_CSV, index=False)
    print(f"  Saved: {PROCESSED_CSV}")

    print("\nAll checks complete.")


if __name__ == '__main__':
    main()
