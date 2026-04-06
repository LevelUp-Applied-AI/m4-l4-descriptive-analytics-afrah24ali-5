"""
Lab 4 — Student Performance EDA + FULL CHALLENGE (Tier 1-3)
No statsmodels required
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os 
import glob

# =============================
# LOAD + CLEAN
# =============================
def load_data(filepath):
    if not os.path.exists(filepath):
        print(f"❌ File not found: {filepath}")
        return pd.DataFrame()

    df = pd.read_csv(filepath)

    os.makedirs("output", exist_ok=True)
    for file in glob.glob("output/*.png"):
        os.remove(file)
    # Profile
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100

    with open("output/data_profile.txt", "w") as f:
        f.write(f"Shape: {df.shape}\n\n")
        f.write(f"Types:\n{df.dtypes}\n\n")
        f.write(f"Missing:\n{missing}\n\n")
        f.write(f"Missing %:\n{missing_pct.round(2)}\n")

    # Clean
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype in [np.float64, np.int64]:
                df[col] = df[col].fillna(df[col].median())
            else:
                df = df.dropna(subset=[col])

    df.to_csv("output/cleaned_data.csv", index=False)

    print("✅ Data loaded & cleaned:", df.shape)
    print ("Old images deleted successfully.")

    return df


# =============================
# DISTRIBUTIONS
# =============================
def plot_distributions(df):
    sns.set_style("whitegrid")

    if "gpa" in df.columns:
        plt.figure()
        sns.histplot(df["gpa"], kde=True)
        plt.title("GPA Distribution")
        plt.savefig("output/gpa_dist.png")
        plt.close()

    if "department" in df.columns:
        plt.figure(figsize=(10,6))
        sns.violinplot(data=df, x="department", y="gpa")
        plt.xticks(rotation=30)
        plt.title("GPA by Department (Violin)")
        plt.savefig("output/violin.png")
        plt.close()

    print("✅ Distributions done")


# =============================
# CORRELATION
# =============================
def plot_correlations(df):
    num = df.select_dtypes(include=np.number)

    if len(num.columns) < 2:
        return None, []

    corr = num.corr()

    plt.figure(figsize=(10,8))
    sns.heatmap(corr, annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.savefig("output/heatmap.png")
    plt.close()

    # top pairs
    pairs = []
    for i in range(len(corr.columns)):
        for j in range(i+1, len(corr.columns)):
            pairs.append((corr.columns[i], corr.columns[j], corr.iloc[i,j]))

    top = sorted(pairs, key=lambda x: abs(x[2]), reverse=True)[:2]
    print("✅ Correlation done. Top pairs:", top)
    return corr, top


# =============================
# HYPOTHESIS TESTS
# =============================
def run_tests(df):
    results = {}

    # Internship t-test
    col = next((c for c in df.columns if "intern" in c.lower()), None)

    if col and "gpa" in df.columns:
        g1 = df[df[col]==1]["gpa"]
        g2 = df[df[col]==0]["gpa"]
        if len(g1) > 5 and len(g2) > 5:
            t, p = stats.ttest_ind(g1, g2, equal_var=False)
            results["ttest"] = (t,p)
            print("Chi-square / t-test:", t, p)

    # Chi-square: Department vs Scholarship
    if "department" in df.columns and "scholarship" in df.columns:
        tab = pd.crosstab(df["department"], df["scholarship"])
        if tab.shape[0]>1 and tab.shape[1]>1:
            chi2, p, _, _ = stats.chi2_contingency(tab)
            results["chi2"] = (chi2,p)
            print("Chi-square test:", chi2, p)

    print("✅ Hypothesis tests done")
    return results


# =============================
# TIER 1: ANOVA + POST-HOC
# =============================
def tier1(df):
    if "department" not in df.columns or "gpa" not in df.columns:
        return

    groups = [g["gpa"].dropna() for _, g in df.groupby("department")]
    if len(groups) > 1:
        f, p = stats.f_oneway(*groups)
        print(f"ANOVA F={f:.3f}, p={p:.6f}")

        if p < 0.05:
            print("Post-hoc pairwise comparisons:")
            deps = df["department"].unique()
            for i in range(len(deps)):
                for j in range(i+1, len(deps)):
                    g1 = df[df["department"]==deps[i]]["gpa"]
                    g2 = df[df["department"]==deps[j]]["gpa"]
                    _, p2 = stats.ttest_ind(g1,g2)
                    print(f"{deps[i]} vs {deps[j]} p={p2:.4f}")
    else:
        print("⚠️ Not enough groups for ANOVA")

# =============================
# TIER 2: AUTO EDA
# =============================
class AutoEDA:
    def __init__(self, df, output_dir="output/autoEDA"):
        self.df = df.copy()
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        sns.set_style("whitegrid")

    def run(self):
        # Numeric distributions
        numeric_cols = self.df.select_dtypes(include=np.number).columns
        for col in numeric_cols:
            plt.figure()
            sns.histplot(self.df[col], kde=True)
            plt.title(f"{col} Distribution")
            plt.savefig(f"{self.output_dir}/{col}_dist.png")
            plt.close()

        # Correlation heatmap
        if len(numeric_cols) > 1:
            plt.figure(figsize=(10,8))
            sns.heatmap(self.df[numeric_cols].corr(), annot=True, cmap="coolwarm")
            plt.title("Correlation Heatmap")
            plt.savefig(f"{self.output_dir}/heatmap.png")
            plt.close()

        # Missing data heatmap
        plt.figure(figsize=(12, len(self.df.columns)*0.5))
        sns.heatmap(self.df.isnull(), cbar=True, yticklabels=False, cmap="viridis")
        plt.title("Missing Data")
        plt.savefig(f"{self.output_dir}/missing.png")
        plt.close()

        # Outlier detection (IQR)
        outliers = {}
        for col in numeric_cols:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            outliers[col] = ((self.df[col]<Q1-1.5*IQR) | (self.df[col]>Q3+1.5*IQR)).sum()
        pd.Series(outliers).to_csv(f"{self.output_dir}/outliers.csv")

        print(f"✅ Tier 2 AutoEDA done in {self.output_dir}")

# =============================
# TIER 3: BOOTSTRAP + POWER ESTIMATE
# =============================
def bootstrap_ci(data, n_boot=10000, confidence=0.95):
    if len(data) < 2:
        return (np.nan, np.nan)
    means = [np.mean(np.random.choice(data, len(data), replace=True)) for _ in range(n_boot)]
    alpha = 1-confidence
    lower = np.percentile(means, 100*alpha/2)
    upper = np.percentile(means, 100*(1-alpha/2))
    return (lower, upper)

def tier3(df):
    col = next((c for c in df.columns if "intern" in c.lower()), None)
    if not col or "gpa" not in df.columns:
        print("⚠️ Missing internship/gpa columns for Tier 3")
        return

    g1 = df[df[col]==1]["gpa"]
    g2 = df[df[col]==0]["gpa"]

    if len(g1) < 2 or len(g2) < 2:
        print("⚠️ Not enough data for Tier 3 analysis")
        return

    ci_g1 = bootstrap_ci(g1)
    ci_g2 = bootstrap_ci(g2)
    print(f"Bootstrap 95% CI - Internship: {ci_g1}")
    print(f"Bootstrap 95% CI - No Internship: {ci_g2}")

    # Approximate effect size
    mean_diff = g1.mean() - g2.mean()
    pooled_sd = np.sqrt((g1.var()+g2.var())/2)
    effect_size = mean_diff / pooled_sd
    print(f"Effect size (Cohen's d, approx): {effect_size:.3f}")

# =============================
# MAIN
# =============================
def main():
    print("🚀 START FULL LAB + CHALLENGE")
    df = load_data("data/student_performance.csv")

    if df.empty:
        return

    plot_distributions(df)
    plot_correlations(df)
    run_tests(df)

    tier1(df)

    auto = AutoEDA(df)
    auto.run()

    tier3(df)

    print("🎉 DONE")


if __name__ == "__main__":
    main()