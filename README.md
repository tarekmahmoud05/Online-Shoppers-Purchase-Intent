# Will This Visitor Buy? — E-commerce Purchase Intent Prediction

A classical machine-learning project that estimates whether an online shopping session will end in a purchase. The project uses the UCI Online Shoppers Purchasing Intention dataset and provides a Streamlit interface for interactive predictions.

## Dataset
- **Source:** [UCI Machine Learning Repository — Dataset 468](https://archive.ics.uci.edu/dataset/468/online)
- **Citation:** Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q
- **License:** CC BY 4.0
- **Expected data:** 12,330 sessions, 17 predictors and target `Revenue`.
- Each row represents a browsing session. `Revenue=True` means the session ended in a purchase.

The CSV is not bundled in this starter package. The training script attempts to fetch it from UCI using `ucimlrepo`. If that fails, download `online_shoppers_intention.csv` from the UCI page and place it in `data/raw/`.

## Project workflow
1. Problem framing and target definition.
2. Dataset audit and exploratory data analysis.
3. Stratified 80/20 train/test split.
4. Missing-value handling, scaling and one-hot encoding inside a scikit-learn `Pipeline` / `ColumnTransformer`.
5. Majority-class baseline and Logistic Regression, Decision Tree and Random Forest.
6. Five-fold stratified cross-validation and grid-search hyperparameter tuning on training data only.
7. Final evaluation on the untouched test set: precision, recall, F1, ROC-AUC, average precision and confusion matrix.
8. Save the complete fitted pipeline with joblib.
9. Streamlit application for non-technical users.

## Run locally (Windows PowerShell)
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/train.py
streamlit run app.py
```

Open the notebook at `notebooks/01_purchase_intent_project.ipynb` and use **Restart & Run All** after installing requirements. It invokes the same reproducible training workflow and displays generated reports/figures.

## Outputs created by training
- `models/purchase_intent_pipeline.joblib`
- `reports/data_audit.json`
- `reports/model_comparison.csv`
- `reports/metrics.json`
- `reports/figures/*.png`

## Important modelling caveat
`PageValues` is derived from Google Analytics page values associated with pages viewed before a transaction. It may encode information that is not available at the moment a live intervention is needed. The project therefore documents this as a potential target-leakage / feature-availability risk. Before using the model to trigger a coupon or chat offer, test a second model without `PageValues` and verify that all features are available at prediction time.

## Repository structure
```text
online_shoppers_purchase_intent/
├── app.py
├── requirements.txt
├── README.md
├── data/raw/                  # place/download source CSV here
├── src/train.py
├── models/                    # generated joblib pipeline
├── reports/                   # generated metrics and figures
├── notebooks/
│   └── 01_purchase_intent_project.ipynb
├── presentation/
│   └── final_presentation.pptx
└── docs/
    ├── linkedin_post.md
    └── cv_bullet_template.md
```


## Experimental Results

The models were successfully trained and evaluated using
12,330 shopping sessions, with an 80/20 stratified split
and five-fold cross-validation.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 85.20% | 51.54% | 74.61% | 0.6096 | 0.8958 |
| Decision Tree | 84.39% | 49.77% | 83.25% | 0.6229 | 0.9096 |
| Random Forest | 87.35% | 56.92% | 75.39% | 0.6486 | 0.9244 |

Random Forest was selected based on its cross-validation
ROC-AUC of 0.9318.

### ROC Curves

![ROC Curves](reports/figures/roc_curves.png)

### Confusion Matrix

![Confusion Matrix](reports/figures/confusion_matrix.png)

### Dataset Distribution

![Dataset Distribution](reports/figures/target_distribution.png)

## Current Status

- Model training and evaluation completed.
- Trained Random Forest pipeline saved.
- Automated Streamlit prediction test passed.
- Public deployment pending.

## Limitations

The dataset contains 125 duplicate rows. Additionally,
PageValues may introduce information leakage in real-time
prediction scenarios. Further validation is recommended
before production deployment.
