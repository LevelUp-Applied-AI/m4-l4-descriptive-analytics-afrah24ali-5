""""
Lab 4 — Student Performance EDA + FULL CHALLENGE (Tier 1-3)
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# =============================
# LOAD + CLEAN
# =============================
def load_data(filepath):
    if not os.path.exists(filepath):
        print(f"❌ File not found: {filepath}")
        return pd.DataFrame()

    df = pd.read_csv(filepath)

    os.makedirs("output", exist_ok=True)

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
    return df


# =============================
# DISTRIBUTIONS
# =============================
def plot_distributions(df):
    sns.set_style("whitegrid")

    if "gpa" in df.columns:
        plt.figure()
        sns.histplot(df["gpa"], kde=True)
        plt.savefig("output/gpa_dist.png")
        plt.close()

    if "department" in df.columns:
        plt.figure()
        sns.violinplot(data=df, x="department", y="gpa")
        plt.xticks(rotation=30)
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

    plt.figure()
    sns.heatmap(corr, annot=True)
    plt.savefig("output/heatmap.png")
    plt.close()

    # top pairs
    pairs = []
    for i in range(len(corr.columns)):
        for j in range(i+1, len(corr.columns)):
            pairs.append((corr.columns[i], corr.columns[j], corr.iloc[i,j]))

    top = sorted(pairs, key=lambda x: abs(x[2]), reverse=True)[:2]

    print("✅ Correlation done:", top)
    return corr, top


# =============================
# HYPOTHESIS TESTS
# =============================
def run_tests(df):
    results = {}

    # internship t-test
    col = next((c for c in df.columns if "intern" in c.lower()), None)

    if col and "gpa" in df.columns:
        g1 = df[df[col] == 1]["gpa"]
        g2 = df[df[col] == 0]["gpa"]

        if len(g1) > 5 and len(g2) > 5:
            t, p = stats.ttest_ind(g1, g2)
            results["ttest"] = (t, p)
            print("t-test:", t, p)

    # chi-square
    if "department" in df.columns and "scholarship" in df.columns:
        tab = pd.crosstab(df["department"], df["scholarship"])
        chi2, p, _, _ = stats.chi2_contingency(tab)
        results["chi2"] = (chi2, p)
        print("chi2:", chi2, p)

    return results


# =============================
# TIER 1 (ANOVA)
# =============================
def tier1(df):
    if "department" not in df.columns:
        return

    groups = [g["gpa"] for _, g in df.groupby("department")]

    if len(groups) > 2:
        f, p = stats.f_oneway(*groups)
        print("ANOVA:", f, p)

        if p < 0.05:
            print("Post-hoc:")
            deps = df["department"].unique()
            for i in range(len(deps)):
                for j in range(i+1, len(deps)):
                    g1 = df[df["department"]==deps[i]]["gpa"]
                    g2 = df[df["department"]==deps[j]]["gpa"]
                    _, p2 = stats.ttest_ind(g1, g2)
                    print(deps[i], "vs", deps[j], "p=", p2)


# =============================
# TIER 3 (BOOTSTRAP)
# =============================
def bootstrap(data):
    means = []
    for _ in range(1000):
        s = np.random.choice(data, len(data), replace=True)
        means.append(np.mean(s))
    return np.percentile(means, [2.5, 97.5])


def tier3(df):
    col = next((c for c in df.columns if "intern" in c.lower()), None)

    if col:
        g1 = df[df[col]==1]["gpa"]
        g2 = df[df[col]==0]["gpa"]

        if len(g1) > 10:
            print("Bootstrap yes:", bootstrap(g1))
            print("Bootstrap no:", bootstrap(g2))


# =============================
# MAIN
# =============================
def main():
    print("🚀 START")

    df = load_data("data/student_performance.csv")

    if df.empty:
        return

    plot_distributions(df)
    plot_correlations(df)
    run_tests(df)

    tier1(df)
    tier3(df)

    print("🎉 DONE")


if __name__ == "__main__":
    main()