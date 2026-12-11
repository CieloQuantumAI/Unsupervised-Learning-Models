# Unsupervised Learning Models

Two worked scikit-learn style examples on real-world tabular data: density-based clustering of Canadian cultural facilities, and a customer-segmentation classifier. Each folder is self-contained, with its own script, dataset and pinned `requirements.txt`.

| Project | Technique | Data |
|---------|-----------|------|
| [`DBScan_vs_HDBScan_museums`](DBScan_vs_HDBScan_museums) | DBSCAN vs. HDBSCAN geographic clustering | ODCAF v1.0 (about 7,970 Canadian cultural facilities) |
| [`K_means_customer_segment`](K_means_customer_segment) | Customer segmentation with scaled features and a K-nearest-neighbours classifier | `Cust_Segmentation.csv` (about 850 customers) |

## Repository structure

```
.
├── DBScan_vs_HDBScan_museums/
│   ├── DBScan_vs_HDBScan.py
│   ├── ODCAF_v1.0.csv
│   ├── Canada_map.zip          # contains Canada.tif (basemap raster)
│   └── requirements.txt
└── K_means_customer_segment/
    ├── k_means_customer_segment.py
    ├── Cust_Segmentation.csv
    └── requirements.txt
```

## Getting started

Each project pins its own dependencies, so use a separate virtual environment per project.

```bash
git clone https://github.com/CieloQuantumAI/Unsupervised-Learning-Models.git
cd Unsupervised-Learning-Models/<project-folder>
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Before running a script, open it and replace the placeholder path near the top:

```python
path = 'your_file_path.csv'  # Replace with your actual file path
```

with the path to the CSV in that folder (for example `ODCAF_v1.0.csv`). The pinned versions (NumPy 2.2, pandas 2.2.3, scikit-learn 1.6.0) need Python 3.10 or newer.

## Projects

### 1. DBSCAN vs. HDBSCAN on Canadian museums (`DBScan_vs_HDBScan_museums`)

Clusters facilities from the Open Database of Cultural and Art Facilities (ODCAF) by geographic proximity and compares two density-based algorithms.

**Pipeline**

1. Load `ODCAF_v1.0.csv` and inspect the `ODCAF_Facility_Type` counts
2. Keep only `Latitude` and `Longitude`, drop rows whose coordinates are `..` (missing), and cast to float
3. Scale the coordinates (multiplied by 2 in the script)
4. **DBSCAN:** `eps=1.0`, `min_samples=3`, Euclidean distance
5. **HDBSCAN:** `min_cluster_size=3`, `min_samples=None`, Euclidean distance
6. Report cluster sizes (label `-1` is noise) and plot the results over a map of Canada

**Key idea:** DBSCAN uses one global density threshold (`eps`), so it struggles when density varies a lot (dense cities vs. sparse regions). HDBSCAN builds a cluster hierarchy and adapts to varying density, usually needing less parameter tuning.

**Dependencies:** `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `hdbscan`, `geopandas`, `contextily`, `shapely` (all pinned in `requirements.txt`). `geopandas` and `hdbscan` may need system geospatial or build tools on some platforms.

`Canada_map.zip` contains `Canada.tif`, a raster basemap of Canada. Unzip it if you want to use it as a local background for the plots.

```bash
cd DBScan_vs_HDBScan_museums
pip install -r requirements.txt
python DBScan_vs_HDBScan.py
```

> **Known issues in the script**
> - It calls `plot_clustered_locations(df, title=...)`, which is **not defined** anywhere in the repo. You need to write this plotting helper (for example with `geopandas` and `contextily`) before the script will run to completion.
> - `StandardScaler` is imported but unused; the coordinates are only multiplied by 2, not standardised.
> - The script is written like a notebook (bare `df.head()` and `value_counts()` lines print nothing outside a notebook), so it works best run cell-by-cell in Jupyter.

### 2. Customer segmentation (`K_means_customer_segment`)

Prepares customer data and trains a K-nearest-neighbours classifier to predict a customer category.

**Pipeline**

1. Load the CSV and inspect the target distribution (`custcat`)
2. Plot a correlation heatmap and rank features by absolute correlation with the target
3. Standardise the features with `StandardScaler`
4. 80/20 train/test split (`random_state=4`)
5. Sweep `K` from 1 to 100, recording test accuracy and its standard error
6. Plot accuracy against `K`, then train the final model with `K = 38`

**Dependencies:** `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn` (pinned in `requirements.txt`).

```bash
cd K_means_customer_segment
pip install -r requirements.txt
python k_means_customer_segment.py
```

> **Known issues**
> - Despite the folder name, the script uses **K-nearest neighbours (supervised classification)**, not K-means clustering.
> - The script expects a numeric target column named `custcat`, but the bundled `Cust_Segmentation.csv` has the columns `Customer Id, Age, Edu, Years Employed, Income, Card Debt, Other Debt, Defaulted, Address, DebtIncomeRatio` and **no `custcat`**. It will raise a `KeyError` unless you point it at a dataset that includes that column.
> - `df.corr()` will also fail on the text `Address` column in current pandas; drop it or use `df.corr(numeric_only=True)`.
> - The final `K = 38` is hard-coded rather than taken from the sweep result.

For genuine unsupervised customer segmentation on this CSV, a natural next step is `KMeans` on the scaled numeric features (excluding `Customer Id` and `Address`), choosing `k` with the elbow method or silhouette score.

## Ideas for extension

- Add the missing `plot_clustered_locations` helper and a saved figure for each algorithm
- Tune `eps` / `min_cluster_size` and compare cluster counts and noise ratios
- Replace the KNN step with real K-means and add silhouette analysis
- Convert the scripts to notebooks

## License

No license file is currently included in this repository. Add one (for example MIT or Apache-2.0) to clarify reuse terms.
