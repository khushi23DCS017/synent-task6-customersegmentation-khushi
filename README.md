# synent-task6-customersegmentation-khushi

Customer segmentation on the Mall Customer Dataset using K-Means clustering.

---

## Problem Statement

Retail malls need to understand customer groups based on **spending behavior** so marketing, promotions, and product placement can be targeted effectively. This project groups mall customers into distinct segments using **Annual Income** and **Spending Score** as primary behavioral features, then derives actionable business insights for each segment.

**Objective:** Group customers based on behavior using unsupervised learning (K-Means clustering).

---

## Dataset Details

| Property | Value |
|----------|--------|
| **Name** | Mall Customer Dataset |
| **Source** | Included in repository (`Mall_Customers.csv`) |
| **Records** | 200 customers |
| **Features** | CustomerID, Genre, Age, Annual Income (k$), Spending Score (1–100) |
| **Target** | None (unsupervised clustering) |
| **Missing values** | None |
| **Duplicates** | None |

**Feature descriptions:**

- **Genre** — Male / Female (encoded for analysis)
- **Age** — Customer age in years
- **Annual Income (k$)** — Annual income in thousands of dollars
- **Spending Score (1–100)** — Spending behavior score assigned by the mall

---

## Approach

### 1. Data Preprocessing

- Loaded and explored the dataset (shape, missing values, duplicates).
- Dropped `CustomerID` (identifier, not a behavioral feature).
- Label-encoded `Genre` (Female = 0, Male = 1).
- Selected **Annual Income** and **Spending Score** as clustering features.
- Applied **StandardScaler** so K-Means treats both features equally.

### 2. Optimal Cluster Selection

- Used the **Elbow Method** (inertia vs. k) and **Silhouette Score** for k = 2 to 10.
- Selected **k = 5** clusters (standard for this dataset; elbow at k ≈ 5).

### 3. K-Means Clustering

- Applied `KMeans(n_clusters=5, random_state=42, n_init=10)`.
- Assigned each customer a cluster label (0–4).
- Named segments from cluster centroids (income vs. spending thresholds).

### 4. Visualization

- Income vs. Spending scatter with centroids
- Boxplots: Age, Income, Spending by cluster
- 3D plot: Age, Income, Spending
- Elbow and silhouette charts

### 5. Segment Labeling & Insights

Segments were labeled from average income and spending per cluster, with marketing strategies per group.

---

## Results

### Model Performance

| Metric | Value |
|--------|--------|
| **Clusters (k)** | 5 |
| **Silhouette Score** | 0.555 |
| **Customers segmented** | 200 |

### Customer Segments

| Segment | Customers | Avg Age | Avg Income | Avg Spending | Marketing focus |
|---------|-----------|---------|------------|--------------|-----------------|
| **Standard** | 81 (40.5%) | 43 | $55k | 50 | Broad promotions, seasonal & family offers |
| **Premium** | 39 (19.5%) | 33 | $87k | 82 | Loyalty programs, VIP events, premium products |
| **Aspirational** | 35 (17.5%) | 41 | $88k | 17 | Quality campaigns, personalized offers |
| **Enthusiasts** | 22 (11.0%) | 25 | $26k | 79 | Trends, flash sales, social media |
| **Budget-Conscious** | 23 (11.5%) | 45 | $26k | 21 | Discounts, value bundles, essentials |

### Key Insights

1. **Premium** customers are the highest-value segment — prioritize retention and upselling.
2. **Aspirational** customers earn well but spend little — high conversion potential with targeted offers.
3. **Enthusiasts** are young and spend heavily despite lower income — ideal for trend-driven campaigns.
4. **Standard** is the largest segment — volume-based promotions work best here.
5. **Budget-Conscious** customers need price-led messaging and value-focused products.

### Output Files

| File | Description |
|------|-------------|
| `customer_segments_output.csv` | All customers with `Cluster` and `Segment` labels |
| `clusters_income_spending.png` | Main cluster visualization |
| `clusters_boxplots.png` | Feature distribution by segment |
| `clusters_3d.png` | 3D cluster view |
| `elbow_silhouette.png` | Optimal k selection |

---

## Project Structure

```
synent-task6-customersegmentation-khushi/
├── README.md
├── requirements.txt
├── Mall_Customers.csv
├── task6_customer_segmentation.ipynb
├── run_task6.py
├── customer_segments_output.csv
└── *.png (visualizations)
```

---

## How to Run

```bash
pip install -r requirements.txt
python run_task6.py
```

Or open and run all cells in `task6_customer_segmentation.ipynb`.

---

## Requirements

- Python 3.8+
- pandas, numpy, matplotlib, seaborn, scikit-learn

---

## Author

**Khushi** — Synent Internship Task 6

> **Repository naming:** `synent-task6-customersegmentation-khushi`  
> Replace `khushi` with your name if publishing under a different GitHub account.
