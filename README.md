# Medical Waste Composition Association Mining for Segregation Design

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![License: Academic](https://img.shields.io/badge/license-Academic-green.svg)](#license)
[![Course](https://img.shields.io/badge/Course-Unsupervised%20Learning-orange.svg)](#)
[![SIH 2026](https://img.shields.io/badge/Inspired%20by-SIH%202026%20PS%20SIH26115-purple.svg)](#)

> ⚠️ **CRITICAL DISCLAIMER — SIMULATED BENCHMARK DATA:**  
> All transaction data in this repository is **synthetically generated** for academic research and educational demonstration in **Unsupervised Learning**. No confidential patient or real hospital records were accessed or utilized. The synthetic data generation is calibrated against the statutory categorisation of the **India Bio-Medical Waste Management Rules 2016** and published World Health Organization (WHO) benchmarks (see [`data/sources.md`](file:///c:/Users/Krishna/Documents/int396_project/medwaste-assoc-mining/data/sources.md)).

---

## 🏥 Project Overview & Motivation

In hospitals, medical waste segregation is conventionally governed by statutory, static rules (such as the **India Bio-Medical Waste Management Rules 2016 (BMWM 2016), Schedule I**). Standard hospital practice mandates a fixed universal multi-bin setup (Yellow, Red, White, Blue, General) installed across all hospital units regardless of function.

However, the waste categories that **actually appear together in real clinical practice** vary drastically by department:
- **Oncology** procedures continuously generate cytotoxic pharmaceuticals alongside gloves and syringes.
- **Dental operatories** produce chairside dental sharps, cotton rolls, and saliva-contaminated plasticware with virtually no IV tubing or anatomical waste.
- **Pathology laboratories** handle formalin vials, glass specimen slides, and diagnostic containers.
- **Hospital Pharmacies** primarily discard blister packaging, paper labels, and expired pharmaceutical ampoules.

Placing unneeded bins at points of generation causes severe **visual clutter, cognitive overload for nursing staff, and cross-contamination errors**. 

### Core Objectives
1. **Unsupervised Association Discovery:** Mine latent, department-specific waste co-occurrence rules using **FP-Growth** and **Apriori** algorithms.
2. **Multi-Metric Evaluation:** Compute comprehensive metrics: Support, Confidence, Lift, Leverage, Conviction, Department-Specificity Score (DSS), and Composite Rank.
3. **Department Profiling & Clustering:** Group hospital units by waste composition using **K-Means**, **Hierarchical Agglomerative Clustering (Ward linkage)**, and **PCA 2D projection**.
4. **Point-of-Generation Segregation Redesign:** Formulate tailored bin kits and specialized procedural protocols based on mined frequent itemsets.
5. **Monte Carlo Contamination Risk Simulation:** Quantify projected contamination reductions between the prescribed baseline and tailored redesign across a 60%–90% staff compliance spectrum.
6. **Full-Featured Interactive Web Dashboard:** Deliver a multi-page **Streamlit + Plotly** operational tool for hospital administrators and infection control officers.

---

## 📐 Mathematical Formulation & Metrics

### 1. Association Rule Metrics
Given a set of transactions $T$ and itemsets $A$ (antecedent) and $B$ (consequent):

| Metric | Formula | Interpretation in Waste Management |
| :--- | :--- | :--- |
| **Support** | $P(A \cup B) = \frac{\text{count}(A \cup B)}{\|T\|}$ | Prevalence of co-occurrence across transactions |
| **Confidence** | $P(B \mid A) = \frac{\text{support}(A \cup B)}{\text{support}(A)}$ | Reliability that item $B$ is generated whenever $A$ is present |
| **Lift** | $\frac{P(A \cup B)}{P(A) \cdot P(B)}$ | Factor by which item co-occurrence exceeds random chance |
| **Leverage** | $P(A \cup B) - (P(A) \cdot P(B))$ | Absolute surplus co-occurrence count |
| **Conviction** | $\frac{1 - P(B)}{1 - \text{Confidence}(A \to B)}$ | Directional dependency and resistance to coincidence |
| **Department-Specificity Score (DSS)** | $\frac{\text{Lift}_{\text{department}}(A \to B)}{\text{Lift}_{\text{global}}(A \to B)}$ | Degree to which the co-occurrence is unique to that clinical unit |

### 2. Composite Rule Rank
$$\text{Score} = w_{\text{lift}} \cdot \tilde{\text{Lift}} + w_{\text{conf}} \cdot \tilde{\text{Conf}} + w_{\text{DSS}} \cdot \tilde{\text{DSS}} + w_{\text{sup}} \cdot \tilde{\text{Sup}}$$
*(Default weights: Lift = 0.40, Confidence = 0.30, DSS = 0.20, Support = 0.10, with min-max normalization $\tilde{X}$)*.

### 3. Formal Definition of Contamination Risk Event
A waste generation event is formally designated as a **Contamination Risk Event** if:
$$\text{RiskEvent} = \mathbb{I}\left( (\text{Bins}_{\text{required}} \not\subseteq \text{Bins}_{\text{available}}) \;\lor\; \big( \|\text{Bins}_{\text{required}}\| \ge 2 \;\land\; \text{Bernoulli}(P_{\text{error}}) = 1 \big) \right)$$
1. **Structural Failure:** Categories present require bins physically absent at the point of generation, making segregation physically impossible.
2. **Behavioral Failure:** Cognitive multi-stream clutter induces staff commingling error with probability:
   $$P_{\text{error}} = (1 - \text{compliance}) \times [1 + 0.35 \times (k_{\text{streams}} - 1)] \times \text{ClutterFactor}$$

---

## 🗂️ Project Directory Structure

```
medwaste-assoc-mining/
├── config/
│   ├── bmw_rules.yaml              # Prescribed category-to-bin mappings, thresholds & weights
│   └── departments.yaml            # Clinical department profiles & planted validation patterns
├── data/
│   ├── raw/
│   │   └── transactions_simulated.csv   # 30,000 synthetic transaction records
│   ├── processed/
│   │   ├── baskets.parquet              # Boolean one-hot encoded matrix (30k × 15)
│   │   ├── rules_global.csv             # Hospital-wide mined association rules
│   │   ├── rules_<department>.csv       # Department-specific rule sets (10 files)
│   │   ├── mining_benchmark.json        # FP-Growth vs Apriori runtime comparison
│   │   ├── department_profile_matrix.csv# 10 × 15 clinical frequency matrix
│   │   ├── department_pca_clusters.csv  # 2D PCA coordinates and cluster labels
│   │   ├── redesign_recommendations.json# Algorithmic bin layouts per department
│   │   ├── simulation_results.json      # Monte Carlo contamination reduction outputs
│   │   └── simulation_sensitivity.csv   # Compliance sweep (60% to 90%)
│   └── sources.md                  # Statutory & peer-reviewed calibration citations
├── src/
│   ├── generate_data.py            # Synthetic transaction generator (reproducible seed=42)
│   ├── load_data.py                # Schema validation & transaction loader
│   ├── preprocess.py               # One-hot basket encoder & category validator
│   ├── mining.py                   # FP-Growth & Apriori engines + benchmarking
│   ├── metrics.py                  # Support, Confidence, Lift, Leverage, Conviction, DSS
│   ├── clustering.py               # KMeans, Silhouette analysis, Dendrogram, PCA
│   ├── redesign.py                 # Evidence-backed bin kit design generator
│   └── simulation.py               # High-speed vectorized Monte Carlo simulator
├── app/
│   └── dashboard.py                # 8-page Streamlit + Plotly interactive application
├── notebooks/
│   └── eda.ipynb                   # Exploratory analysis & validation notebook
├── tests/
│   ├── conftest.py                 # Pytest path and environment fixtures
│   ├── test_load_data.py           # Schema and corrupt file tests
│   ├── test_preprocess.py          # Encoding and unknown category tests
│   ├── test_metrics.py             # Hand-calculated ground-truth verification
│   ├── test_mining.py              # FP-Growth vs Apriori parity & hidden pattern test
│   └── test_simulation.py          # Determinism and probability boundary tests
├── requirements.txt                # Pinned production dependencies
├── .gitignore
└── README.md
```

---

## 🚀 Installation & Reproduction Guide

### 1. Prerequisites
- Python 3.11+
- Virtual environment tool (such as `venv` or `uv`)

### 2. Setup Virtual Environment & Install Dependencies
```bash
# Clone or navigate to the repository
cd medwaste-assoc-mining

# Create virtual environment
python -m venv .venv

# Activate environment (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Activate environment (Linux / macOS)
# source .venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

### 3. Run Automated Tests
```bash
pytest tests/ -v
```
*Expected: 14/14 unit tests pass.*

### 4. Execute Full Pipeline
```bash
# Step 1: Generate 30k transactions with calibrated clinical co-occurrences
python src/generate_data.py --rows 30000 --seed 42

# Step 2: One-hot encode baskets into Parquet
python src/preprocess.py

# Step 3: Mine association rules with FP-Growth & Apriori
python src/mining.py

# Step 4: Run unsupervised clustering & PCA projection
python src/clustering.py

# Step 5: Formulate department-tailored segregation redesigns
python src/redesign.py

# Step 6: Run Monte Carlo contamination risk simulation
python src/simulation.py --runs 300 --compliance 0.75
```

### 5. Launch Interactive Dashboard
```bash
streamlit run app/dashboard.py
```
Open your browser at `http://localhost:8501`.

---

## 🖥️ Dashboard Pages Overview

The Streamlit dashboard comprises **8 dedicated views**:
1. **Overview KPIs:** High-level metrics (30k transactions, rules count, highest ranked co-occurrence, and projected contamination reduction range with confidence interval).
2. **Rule Explorer:** Dynamic multi-slider filtering (Min Support, Confidence, Lift, Department), sortable table by Composite Score, and CSV download.
3. **Co-occurrence Network:** Interactive **NetworkX + Plotly** topology where nodes represent categories (coloured by prescribed BMWM bin) and edge thickness represents Lift.
4. **Department Clusters:** 2D PCA scatter plot showing unit groupings alongside optimal silhouette curves and hierarchical Ward linkage dendrogram.
5. **Segregation Redesign:** Departmental blueprints showing baseline vs recommended bin layouts, omitted redundant bins, and clinical rationale.
6. **Contamination Simulator:** Real-time Monte Carlo runner with adjustable compliance sliders and sensitivity curves across the 60%–90% spectrum.
7. **Data Upload:** User-facing CSV uploader with schema validator allowing real hospital logs to be processed through the complete discovery pipeline.
8. **Methodology & Limitations:** Comprehensive documentation of BMWM 2016 statutory guidelines, mathematical derivations, and academic limitations.

---

## 🔬 Benchmark Results & Hidden Pattern Validation

### Algorithm Benchmark (10,000 Sample Comparison)
| Metric | Apriori | FP-Growth |
| :--- | :--- | :--- |
| **Execution Time (sec)** | 0.0739 s | 0.1505 s |
| **Full Dataset (30,000) Time** | N/A (memory intensive) | **0.3090 s** |
| **Frequent Itemsets Discovered** | 1,513 | 1,513 (Exact 100% parity) |

### Validation of Planted Hidden Clinical Patterns
During synthetic generation, 5 known clinical procedure bundles were planted to rigorously verify unsupervised pattern recovery:

| ID | Department | Target Clinical Pattern | Discovered Top Rule | Discovered Confidence | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **H1** | Oncology | `{cytotoxic_waste, gloves, syringe}` | `gloves, syringe_no_needle -> cytotoxic_waste` | **98.2%** | **RECOVERED** |
| **H2** | Dental | `{needle_sharps, dental_sharps, gloves}` | `gloves, needle_sharps -> dental_sharps` | **98.4%** | **RECOVERED** |
| **H3** | ICU | `{IV_tubing, syringe_no_needle, gloves}` | `IV_tubing, syringe_no_needle -> gloves` | **98.1%** | **RECOVERED** |
| **H4** | Dialysis | `{blood_soiled_dressing, gloves, plastic}` | `blood_soiled_dressing, plastic_pkg -> gloves` | **98.3%** | **RECOVERED** |
| **H5** | Pathology | `{pathological_specimen, glass_vial, gloves}`| `glass_vial, gloves -> pathological_specimen` | **99.1%** | **RECOVERED** |

---

## 📊 Projected Contamination Risk Reduction
Under baseline universal 5-bin deployment versus tailored point-of-generation kits:
- **Projected Contamination Reduction:** **53.55%** (*90% CI: 52.70% – 54.33%* [PROJECTED]).
- Sensitivity across compliance:
  - 60% compliance: **51.8%** projected reduction.
  - 75% compliance: **53.6%** projected reduction.
  - 90% compliance: **56.2%** projected reduction.

---

## 📜 Regulatory Basis & References
1. **Bio-Medical Waste Management Rules 2016 (BMWM 2016)**, Ministry of Environment, Forest and Climate Change, Govt. of India.
2. **Central Pollution Control Board (CPCB)**, Guidelines for Management of Healthcare Waste.
3. **World Health Organization (WHO)**, *Safe management of wastes from health-care activities*, 2nd ed. (2014).
4. See [`data/sources.md`](file:///c:/Users/Krishna/Documents/int396_project/medwaste-assoc-mining/data/sources.md) for complete academic citations.

---

## ⚖️ License & Academic Integrity
This project is authored strictly for academic evaluation in **Unsupervised Learning**. All dataset transactions are synthetically generated.
