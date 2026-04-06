"""
FULL EDA + ADVANCED ANALYSIS (Tier 1, 2, 3)
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.power import TTestIndPower


# =============================
# LOAD + CLEAN
# =============================
def load_and_profile(filepath):
    """Load the dataset and generate a data profile report.

    Args:
        filepath: path to the CSV file (e.g., 'data/student_performance.csv')

    Returns:
        DataFrame: the loaded dataset

    Side effects:
        Saves a text profile to output/data_profile.txt containing:
        - Shape (rows, columns)
        - Data types for each column
        - Missing value counts per column
        - Descriptive statistics for numeric columns
    """
    os.makedirs("output", exist_ok=True)

    if not os.path.exists(filepath):
        raise FileNotFoundError(filepath)

    df = pd.read_csv(filepath)

    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100

    with open("output/data_profile.txt", "w") as f:
        f.write(f"Shape: {df.shape}\n\n")
        f.write(f"Types:\n{df.dtypes}\n\n")
        f.write(f"Missing:\n{missing}\n\n")
        f.write(f"Missing %:\n{missing_pct.round(2)}\n\n")

    # CLEAN
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype in [np.float64, np.int64]:
                df[col] = df[col].fillna(df[col].median())
            else:
                df = df.dropna(subset=[col])

    df.to_csv("output/clean.csv", index=False)

    return df


# =============================
# DISTRIBUTIONS
# =============================
def plot_distributions(df):
    """Create distribution plots for key numeric variables.

    Args:
        df: pandas DataFrame with the student performance data

    Returns:
        None

    Side effects:
        Saves at least 3 distribution plots (histograms with KDE or box plots)
        as PNG files in the output/ directory. Each plot should have a
        descriptive title that states what the distribution reveals.
    """
    # GPA Distribution
    sns.set_style("whitegrid")

    if "gpa" in df.columns:
        plt.figure()
        sns.histplot(df["gpa"].dropna(), kde=True)
        plt.savefig("output/gpa.png")
        plt.close()

    if "department" in df.columns and "gpa" in df.columns:
        plt.figure()
        sns.violinplot(data=df, x="department", y="gpa")
        plt.xticks(rotation=30)
        plt.savefig("output/violin.png")
        plt.close()


# =============================
# CORRELATION
# =============================
def plot_correlations(df):
    num = df.select_dtypes(include=np.number)

    corr = num.corr()

    plt.figure()
    sns.heatmap(corr, annot=True)
    plt.savefig("output/heatmap.png")
    plt.close()

    return corr


# =============================
# BOOTSTRAP
# =============================
def bootstrap_ci(data, n=10000):
    means = []
    for _ in range(n):
        sample = np.random.choice(data, size=len(data), replace=True)
        means.append(np.mean(sample))

    return np.percentile(means, [2.5, 97.5])


# =============================
# SIMULATION
# =============================
def simulate_false_positive():
    count = 0
    runs = 1000

    for _ in range(runs):
        a = np.random.normal(0, 1, 100)
        b = np.random.normal(0, 1, 100)

        _, p = stats.ttest_ind(a, b)
        if p < 0.05:
            count += 1

    print("False positive rate:", count / runs)


# =============================
# TESTS
# =============================
def run_tests(df):
    results = {}

    # T-test
    if "has_internship" in df.columns:
        g1 = df[df["has_internship"] == "Yes"]["gpa"]
        g2 = df[df["has_internship"] == "No"]["gpa"]

        t, p = stats.ttest_ind(g1, g2)
        results["ttest"] = (t, p)

        # bootstrap
        print("Bootstrap CI Yes:", bootstrap_ci(g1))
        print("Bootstrap CI No:", bootstrap_ci(g2))

        # power
        effect = abs(g1.mean() - g2.mean()) / np.sqrt((g1.var()+g2.var())/2)
        power = TTestIndPower().solve_power(effect, power=0.8, alpha=0.05)
        print("Required sample size:", int(power))

    # ANOVA
    if "department" in df.columns:
        groups = [g["gpa"] for _, g in df.groupby("department")]

        if len(groups) > 2:
            f, p = stats.f_oneway(*groups)
            results["anova"] = (f, p)

            print("ANOVA:", f, p)

            # post hoc
            if p < 0.05:
                deps = df["department"].unique()
                for i in range(len(deps)):
                    for j in range(i+1, len(deps)):
                        g1 = df[df["department"]==deps[i]]["gpa"]
                        g2 = df[df["department"]==deps[j]]["gpa"]
                        _, p2 = stats.ttest_ind(g1, g2)
                        print(f"{deps[i]} vs {deps[j]}:", p2)

    # Chi-square
    if "department" in df.columns and "scholarship" in df.columns:
        tab = pd.crosstab(df["department"], df["scholarship"])
        chi2, p, _, _ = stats.chi2_contingency(tab)
        results["chi2"] = (chi2, p)

    return results


# =============================
# AUTO EDA (Tier 2)
# =============================
def auto_eda(df):
    os.makedirs("output/auto", exist_ok=True)

    df.describe().to_csv("output/auto/summary.csv")

    for col in df.select_dtypes(include=np.number).columns:
        plt.figure()
        sns.histplot(df[col])
        plt.savefig(f"output/auto/{col}.png")
        plt.close()


# =============================
# MAIN
# =============================
def main():
    """Run the full EDA pipeline."""
    os.makedirs("output", exist_ok=True)

    df = load_and_profile("data/student_performance.csv")

    plot_distributions(df)
    plot_correlations(df)

    run_tests(df)

    auto_eda(df)

    simulate_false_positive()

    print("DONE")


if __name__ == "__main__":
    main()
