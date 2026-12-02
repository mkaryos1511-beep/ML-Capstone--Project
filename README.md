# ML Capstone Project: Predicting and Profiling Diabetes

A complete machine learning pipeline on one medical dataset (Pima Indians Diabetes): data acquisition, cleaning, exploratory analysis, modeling with three types of algorithm (regression, classification, clustering), evaluation and reporting.

- **Final report:** [project_report.pdf](project_report.pdf)
- **Google Colab notebook:** https://colab.research.google.com/drive/1B7-ixEO4-HFHEjWhDcGvgf8UkWxlIfj4?usp=sharing

## Team

| No. | Name | Student ID |
|-----|------|------------|
| 1 | Mkaryos Madhat | 2024009368 |
| 2 | Mohamed Mustafa Mohamed Sadik | 2024023488 |
| 3 | Motaz Mohamad Elkozpare | 2024019543 |

## Dataset

Pima Indians Diabetes dataset (Kaggle / UCI Machine Learning Repository): 768 patients (female, at least 21 years old, of Pima Indian heritage), 8 numeric medical features and a binary target `Outcome` (1 = diabetes, 0 = no diabetes). The raw file is in [`data/diabetes.csv`](data/diabetes.csv).

Important: the file has no `NaN`, but Glucose, BloodPressure, SkinThickness, Insulin and BMI use `0` for measurements that were never taken. These zeros are treated as missing values.

## Tasks

| Task | Model | Target |
|------|-------|--------|
| Regression | Linear Regression (Random Forest as a non-linear comparison) | BMI |
| Classification | Logistic Regression (baseline, balanced class weights, tuned threshold) | Outcome |
| Clustering | K-Means (K = 3), without the label | none |

## Main results (test set)

- **Regression (BMI):** Linear Regression R2 = 0.372, RMSE = 5.05 (mean baseline RMSE = 6.38). Random Forest R2 = 0.388, RMSE = 4.99.
- **Classification (diabetes):** balanced Logistic Regression: accuracy 0.734, precision 0.603, recall 0.704, ROC-AUC 0.813. Lowering the threshold to 0.28 raises recall to 0.833.
- **Clustering:** K = 3, silhouette = 0.195. The clusters separate low-risk patients (13% diabetic) from higher-risk groups (52% diabetic).

See the report for the full discussion, limitations and next steps.

## Preprocessing in short

- Zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are converted to `NaN` and filled with the training-set median inside a scikit-learn `Pipeline` (no data leakage).
- For the BMI regression, rows with a missing BMI are removed because BMI is the target.
- Features are standardized with `StandardScaler`; data is split 80% train / 20% test (`random_state = 42`, stratified for classification).

## Repository structure

```
ML-Capstone-Project/
├── data/
│   └── diabetes.csv
├── notebooks/
│   └── ml_capstone.ipynb
├── results/            (figures saved by the notebook)
├── README.md
└── project_report.pdf
```

## How to run

**Option 1: Google Colab.** Open the Colab link above and run all cells. If `diabetes.csv` is not found, the notebook asks you to upload it from `data/`.

**Option 2: locally.**

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook notebooks/ml_capstone.ipynb
```

Run the notebook from the `notebooks/` folder: it reads `../data/diabetes.csv` and saves the figures in `../results/`.

## Notes

The models are for learning purposes and are not clinical tools. All patients belong to one population, so the results should not be generalized to other groups.
