# Amazon Hybrid Recommender System

<p align="left">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white" alt="Jupyter" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white" alt="pandas" />
</p>

A hybrid recommendation engine that combines Association Rule Mining with TF-IDF Content-Based Filtering, applied to Amazon product reviews.

---

## Project Overview

- Mines frequent itemsets and association rules using the **Apriori algorithm**
- Builds product content vectors using **TF-IDF** on review text
- Combines both methods into a **weighted hybrid scoring formula**
- Evaluates performance using **leave-one-out Precision and Recall**
- Supports interactive product recommendations with tunable alpha values

---

## Repository Structure

```
Amazon-Hybrid-Recommender/
├── README.md                   ← project documentation
├── .gitignore                  ← files excluded from version control
├── docs/
│   └── report.pdf              ← full project report
└── hybrid_recommender.ipynb    ← main notebook (data, model, evaluation)
```

---

## Dataset

This project uses the **Amazon Fine Food Reviews** dataset (568,454 reviews).

Download `Reviews.csv` from Kaggle and place it in the root folder before running:
👉 https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews

---

## How to Run

**Requirements:**
```bash
pip install mlxtend scikit-learn pandas
```

**Steps:**
1. Download `Reviews.csv` from the Kaggle link above and place it in the root folder
2. Open `hybrid_recommender.ipynb` in Jupyter Notebook or Google Colab
3. Run all cells in order
4. Use the last cell to interactively test recommendations for any product ID

---

## Results

| α | Precision | Recall |
|---|-----------|--------|
| 0.0 (Pure TF-IDF) | 0.119 | 0.597 |
| 0.25 | 0.122 | 0.609 |
| 0.5 (Equal Hybrid) | 0.123 | 0.613 |
| 0.75 | 0.123 | 0.613 |
| 1.0 (Pure AR) | 0.123 | 0.613 |

Best performance achieved at **α = 0.5** — equal weighting of both methods.

---

## Key Findings

- The hybrid model consistently outperforms pure TF-IDF across all alpha values
- Association rules are the dominant signal in this dataset — performance stabilizes at α = 0.5
- 79% of products (558/704) have no association rules, making TF-IDF an essential fallback
- Data sparsity (avg 2.44 products/transaction) is the main limiting factor for precision

---

## Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Core programming language |
| pandas | Data loading and preprocessing |
| mlxtend | Apriori algorithm and association rules |
| scikit-learn | TF-IDF vectorization and cosine similarity |
| Jupyter Notebook | Development environment |
