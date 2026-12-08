"""Generates a complete, runnable eda.ipynb notebook using nbformat and matplotlib."""

from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

# Cell 1: Markdown title
cells.append(nbf.v4.new_markdown_cell("""# Exploratory Data Analysis: Medical Waste Composition Association Mining
### Course: Unsupervised Learning | Inspired by SIH 2026 PS SIH26115

> ⚠️ **SIMULATED DATA NOTICE:** All transaction logs analyzed in this notebook are **synthetically generated** for academic research in unsupervised pattern mining. Marginal frequencies and clinical streams are calibrated to India Bio-Medical Waste Management Rules 2016 and WHO 2014 guidelines.
"""))

# Cell 2: Imports and Setup
cells.append(nbf.v4.new_code_cell("""import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yaml

# Set styling
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["font.size"] = 10

print("Environment initialized successfully.")
"""))

# Cell 3: Markdown Section 1
cells.append(nbf.v4.new_markdown_cell("""## 1. Data Ingestion and Schema Inspection"""))

# Cell 4: Load raw transactions
cells.append(nbf.v4.new_code_cell("""data_path = Path("../data/raw/transactions_simulated.csv")
df = pd.read_csv(data_path, comment="#")

print(f"Total Transactions: {len(df):,}")
print(f"Columns: {list(df.columns)}")
display(df.head())
"""))

# Cell 5: Markdown Section 2
cells.append(nbf.v4.new_markdown_cell("""## 2. Waste Category Frequencies & BMWM 2016 Colour Coding"""))

# Cell 6: Category frequencies plot
cells.append(nbf.v4.new_code_cell("""with open("../config/bmw_rules.yaml", "r") as f:
    bmw_cfg = yaml.safe_load(f)

c2b = bmw_cfg["category_bin_mapping"]

# Explode items
item_series = df["items"].str.split("|").explode()
cat_counts = item_series.value_counts().sort_values(ascending=True)

bar_colors = [
    "#F1C40F" if c2b.get(cat) == "Yellow" else
    "#E74C3C" if c2b.get(cat) == "Red" else
    "#BDC3C7" if c2b.get(cat) == "White" else
    "#3498DB" if c2b.get(cat) == "Blue" else "#2ECC71"
    for cat in cat_counts.index
]

fig, ax = plt.subplots(figsize=(10, 6))
cat_counts.plot(kind="barh", color=bar_colors, edgecolor="#2C3E50", ax=ax)
ax.set_title("Total Frequency of Waste Categories (Coloured by Prescribed Bin)", fontsize=13, fontweight="bold")
ax.set_xlabel("Total Transaction Occurrences")
ax.set_ylabel("Waste Category")
plt.tight_layout()
plt.show()
"""))

# Cell 7: Markdown Section 3
cells.append(nbf.v4.new_markdown_cell("""## 3. Department × Waste Category Co-occurrence Heatmap"""))

# Cell 8: Heatmap with Matplotlib
cells.append(nbf.v4.new_code_cell("""profile_path = Path("../data/processed/department_profile_matrix.csv")
if profile_path.is_file():
    dept_matrix = pd.read_csv(profile_path, index_col="department")
else:
    dummies = df["items"].str.get_dummies(sep="|")
    dummies["department"] = df["department"]
    dept_matrix = dummies.groupby("department").mean()

fig, ax = plt.subplots(figsize=(12, 7))
cax = ax.imshow(dept_matrix.values, cmap="YlGnBu", aspect="auto")
fig.colorbar(cax, label="Mean Occurrence Rate")

ax.set_xticks(range(len(dept_matrix.columns)))
ax.set_yticks(range(len(dept_matrix.index)))
ax.set_xticklabels(dept_matrix.columns, rotation=45, ha="right")
ax.set_yticklabels(dept_matrix.index)

# Loop over data dimensions and create text annotations
for i in range(len(dept_matrix.index)):
    for j in range(len(dept_matrix.columns)):
        text = ax.text(j, i, f"{dept_matrix.values[i, j]:.2f}",
                       ha="center", va="center", color="black" if dept_matrix.values[i, j] < 0.6 else "white", fontsize=8)

ax.set_title("Department Waste Generation Profile Matrix", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()
"""))

# Cell 9: Markdown Section 4
cells.append(nbf.v4.new_markdown_cell("""## 4. Transaction Basket Size Distribution"""))

# Cell 10: Basket size histogram
cells.append(nbf.v4.new_code_cell("""df["basket_size"] = df["items"].apply(lambda s: len(str(s).split("|")))

fig, ax = plt.subplots(figsize=(8, 4))
df["basket_size"].value_counts().sort_index().plot(kind="bar", color="#2980B9", edgecolor="#1B4F72", ax=ax)
ax.set_title("Distribution of Waste Categories per Transaction Basket", fontsize=12, fontweight="bold")
ax.set_xlabel("Distinct Waste Categories Present")
ax.set_ylabel("Transaction Count")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

print(f"Mean basket size: {df['basket_size'].mean():.2f}")
print(f"Median basket size: {df['basket_size'].median()}")
"""))

# Cell 11: Markdown Section 5
cells.append(nbf.v4.new_markdown_cell("""## 5. Temporal & Shift Distribution"""))

# Cell 12: Shift barplot
cells.append(nbf.v4.new_code_cell("""fig, ax = plt.subplots(figsize=(7, 4))
df["shift"].value_counts().plot(kind="bar", color=["#16A085", "#27AE60", "#2ECC71"], edgecolor="#117A65", ax=ax)
ax.set_title("Transaction Distribution Across Hospital Shifts", fontsize=12, fontweight="bold")
ax.set_xlabel("Shift")
ax.set_ylabel("Transactions")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
"""))

# Cell 13: Markdown Section 6
cells.append(nbf.v4.new_markdown_cell("""## 6. Discovered Association Rules Overview (FP-Growth)"""))

# Cell 14: Rules summary
cells.append(nbf.v4.new_code_cell("""rules_path = Path("../data/processed/rules_global.csv")
if rules_path.is_file():
    rules_df = pd.read_csv(rules_path)
    print(f"Total Discovered Global Rules: {len(rules_df)}")
    display(rules_df[["rule", "support", "confidence", "lift", "department_specificity_score", "composite_score"]].head(10))
else:
    print("Run `python src/mining.py` to generate global rules.")
"""))

# Cell 15: Markdown Section 7
cells.append(nbf.v4.new_markdown_cell("""## 7. Ground Truth Hidden Patterns Recovery Validation

We verify whether our unsupervised FP-Growth miner successfully surfaced the 5 planted hidden clinical co-occurrences:
- **H1 (Oncology):** `{cytotoxic_waste, gloves, syringe_no_needle}`
- **H2 (Dental):** `{needle_sharps, dental_sharps, gloves}`
- **H3 (ICU):** `{IV_tubing, syringe_no_needle, gloves}`
- **H4 (Dialysis):** `{blood_soiled_dressing, gloves, plastic_packaging}`
- **H5 (Pathology):** `{pathological_specimen, glass_vial, gloves}`
"""))

# Cell 16: Check hidden patterns
cells.append(nbf.v4.new_code_cell("""for h_id, dept, items in [
    ("H1", "oncology", ["cytotoxic_waste", "syringe_no_needle"]),
    ("H2", "dental", ["dental_sharps", "needle_sharps"]),
    ("H3", "icu", ["IV_tubing", "syringe_no_needle"]),
    ("H4", "dialysis", ["blood_soiled_dressing", "plastic_packaging"]),
    ("H5", "pathology", ["pathological_specimen", "glass_vial"]),
]:
    f = Path(f"../data/processed/rules_{dept}.csv")
    if f.is_file():
        d_df = pd.read_csv(f)
        match = d_df[
            d_df["rule"].str.contains(items[0], case=False) &
            d_df["rule"].str.contains(items[1], case=False)
        ]
        if not match.empty:
            top_m = match.iloc[0]
            print(f"[RECOVERED {h_id}] {dept.upper():10s}: {top_m['rule']} | Lift: {top_m['lift']:.2f} | Conf: {top_m['confidence']:.2f}")
        else:
            print(f"[NOT FOUND {h_id}] {dept.upper()}: Pattern not discovered in top rules.")
"""))

nb.cells = cells

output_file = Path("C:/Users/Krishna/Documents/int396_project/medwaste-assoc-mining/notebooks/eda.ipynb")
with open(output_file, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Notebook successfully written to {output_file}")
