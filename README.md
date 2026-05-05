# Amazon Hybrid Recommender System

<p align="left">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white" alt="Jupyter" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white" alt="pandas" />
  <img src="https://img.shields.io/badge/mlxtend%20%28FP--Growth%29-00BFFF?style=flat-square&logo=python&logoColor=white" alt="mlxtend" />
</p>

A hybrid recommendation engine that combines Association Rule Mining (Apriori) with TF-IDF Content-Based Filtering, applied to the Amazon Fine Food Reviews dataset. The system recommends products based on both user co-purchase behavior and product content similarity.

---

## Project Overview

- Mines frequent itemsets and association rules using the **Apriori algorithm**
- Builds product content vectors using **TF-IDF** on combined review text (Summary + Text)
- Combines both methods into a **weighted hybrid scoring formula**: `hybrid_score = α × confidence + (1 - α) × cosine_similarity`
- Evaluates performance using **leave-one-out Precision and Recall** across 5 alpha values
- Supports **interactive product recommendations** with tunable alpha and k parameters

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

This project uses the **Amazon Fine Food Reviews** dataset (568,454 reviews spanning 1999–2012).

Download `Reviews.csv` from Kaggle and place it in the root folder before running:
 https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews

The dataset includes the following fields:

| Field | Description |
|-------|-------------|
| ProductId | Unique identifier for the product |
| UserId | Unique identifier for the reviewer |
| Score | Rating between 1 and 5 |
| Summary | Short title of the review |
| Text | Full detailed review text |

---

## Preprocessing

The data was preprocessed in the following order:

1. **Random sampling** — 50,000 records drawn using `random_state=42` for reproducibility
2. **Positive interactions only** — kept only reviews with Score ≥ 4 (products users genuinely liked)
3. **Remove inactive users** — removed users who reviewed fewer than 2 products (can't form association rules with 1 item)
4. **Remove rare products** — removed products appearing fewer than 4 times (too rare to form meaningful rules)

| Step | Records Remaining |
|------|-------------------|
| After sampling | 50,000 |
| After keeping Score ≥ 4 | 39,105 |
| After removing inactive users | 11,330 |
| After removing rare products | 5,460 |
| **Final** | **5,460 records, 2,755 users, 704 products** |

**Transaction Construction:** Each user's positively reviewed products are grouped into one transaction. After filtering for transactions with at least 2 products, the final dataset contains **1,883 transactions** with an average of **2.44 products per transaction**.

---

## How It Works

### 1. Association Rule Mining (Apriori)

The Apriori algorithm finds products that frequently appear together in user transactions. Three key metrics are used:

| Metric | Formula | Meaning |
|--------|---------|---------|
| Support | count(A∪B) / N | How often A and B appear together |
| Confidence | support(A∪B) / support(A) | Given A, how likely is B |
| Lift | confidence(A→B) / support(B) | Is the association stronger than random chance |

**Parameters used:**
- `min_support = 0.002` — product combo must appear in at least 4 transactions
- `min_confidence = 0.1` — at least 10% conditional probability
- `min_lift = 1.0` — only genuine associations

**Result:** 657 frequent itemsets → 260 association rules covering 146 out of 704 products.

---

### 2. TF-IDF Content-Based Filtering

TF-IDF converts each product's review text into a numerical vector, enabling content similarity comparison.

- All reviews for the same product are aggregated into one document (Summary + Text)
- `TfidfVectorizer(stop_words="english")` removes common uninformative words
- Cosine similarity is computed between every pair of product vectors

**Result:** Each product is a vector of 12,364 unique terms. The cosine similarity matrix is 704×704, with scores between 0 (completely different) and 1 (identical content).

---

### 3. Hybrid Scoring Formula

```
hybrid_score = α × confidence + (1 - α) × cosine_similarity
```

| α | Method |
|---|--------|
| 0.0 | Pure TF-IDF |
| 0.25 | Mostly TF-IDF |
| 0.5 | Equal hybrid |
| 0.75 | Mostly AR |
| 1.0 | Pure AR |

- If a product has AR rules → both components contribute to the score
- If a product has no AR rules → system falls back entirely to TF-IDF
- The input product itself is always excluded from recommendations

---

## Evaluation

The system was evaluated using **leave-one-out** evaluation:
- For each transaction, the **last product** is hidden as ground truth
- The **first product** is used as the seed input
- The system recommends top 5 products and checks if the hidden product appears

**Metrics:**
- **Precision** = hits / (total users × k) — of all recommendations made, how many were correct
- **Recall** = hits / total users — of all users, for how many did we correctly predict the hidden product

### Results

| α | Precision | Recall |
|---|-----------|--------|
| 0.0 (Pure TF-IDF) | 0.119 | 0.597 |
| 0.25 | 0.122 | 0.609 |
| 0.5 (Equal Hybrid) | 0.123 | 0.613 |
| 0.75 | 0.123 | 0.613 |
| 1.0 (Pure AR) | 0.123 | 0.613 |

---

## Sample Output

```
==================================================
Sample 1
Seed product: 7310172001

--- Association Rules Candidates ---
  B001B4VOQI  conf=0.333

--- TF-IDF Content Candidates ---
  B0002DGRQ6  cosine=0.767
  B001B4VOQI  cosine=0.753
  B000255OIG  cosine=0.720

--- Hybrid Top-5 Recommendations (alpha=0.5) ---
  1. B001B4VOQI  hybrid_score=0.543
  2. B0002DGRQ6  hybrid_score=0.384
  3. B000255OIG  hybrid_score=0.360
  4. B0002DGRSY  hybrid_score=0.348
  5. B0007A0AQW  hybrid_score=0.326

==================================================
Sample 2
Seed product: B00020HHGS

--- Association Rules Candidates ---
  No AR rules found for this product

--- TF-IDF Content Candidates ---
  B0006I5M2M  cosine=0.687
  B00412W76S  cosine=0.600
  B001GCTTRQ  cosine=0.554

--- Hybrid Top-5 Recommendations (alpha=0.5) ---
  1. B0006I5M2M  hybrid_score=0.344
  2. B00412W76S  hybrid_score=0.300
  3. B001GCTTRQ  hybrid_score=0.277
  4. B000FVBYCW  hybrid_score=0.277
  5. B007RLRCLK  hybrid_score=0.258
```

---

## Key Findings

- The hybrid model consistently outperforms pure TF-IDF across all alpha values
- Association rules are the dominant signal — performance stabilizes at α = 0.5
- 79% of products (558/704) have no association rules due to data sparsity, making TF-IDF an essential fallback
- Data sparsity (avg 2.44 products/transaction) is the main limiting factor for precision
- The relatively low precision (0.123) is realistic — with 704 products to choose from, correctly predicting one hidden product in 5 recommendations is genuinely challenging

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
4. Use the last interactive cell to test recommendations:
   - Enter any product ID from the displayed list
   - Choose an alpha value (0.0 to 1.0)
   - Choose how many recommendations to return (k)
   - Type `quit` to exit

---

## Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Core programming language |
| pandas | Data loading and preprocessing |
| mlxtend | Apriori algorithm and association rules |
| scikit-learn | TF-IDF vectorization and cosine similarity |
| Jupyter Notebook | Development environment |
