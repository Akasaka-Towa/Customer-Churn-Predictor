# Customer Churn Prediction (Telecom)

## Team Members
- Tanmay Agarwal
- Aryan Sinha
- Saksham Pandey
- Shakshat Pandey

Predict which telecom customers are likely to cancel their service so the company can reach out with a retention offer before they leave. The project trains and compares four classifiers in a Jupyter notebook and serves the selected model through a three-tab Streamlit web app.

## Live App
- **Streamlit Community Cloud:** https://customer-churn-predictor-adkovevsgg5swmdjhb9bdm.streamlit.app/

## Dataset
Uses the **IBM Telco Customer Churn** dataset, loaded directly inside `churn_notebook.ipynb` from:
`https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`

- **Size:** 7,043 rows × 21 columns (`customerID`, `Churn`, and 19 customer/service features)
- **Target (`Churn`):** `No` = 73.5% (`0.735`), `Yes` = 26.5% (`0.265`)

## Approach
1. **Cleaning & EDA:** Converts `TotalCharges` to numeric with `pd.to_numeric(..., errors="coerce")`, turning blank values into `NaN`. Plots class balance (`Churn`), `Contract` vs. `Churn`, and the `tenure` distribution by `Churn`.
2. **Split & Preprocessing:** Maps `Churn == "Yes"` to `1` (otherwise `0`), drops `customerID` and `Churn`, and creates an 80/20 stratified train/test split (`random_state=42`; test set has 1,409 rows). A `ColumnTransformer` preprocesses:
   - **Numeric features (`tenure`, `MonthlyCharges`, `TotalCharges`):** median imputation (`SimpleImputer(strategy="median")`) followed by `StandardScaler`.
   - **Remaining 16 features:** `OneHotEncoder(handle_unknown="ignore")` (this includes `SeniorCitizen`).
3. **Models Compared:** Each model is wrapped in a scikit-learn `Pipeline` with a cloned preprocessor:
   - Logistic Regression (`max_iter=3000`)
   - Random Forest (`n_estimators=300`, `min_samples_leaf=5`, `random_state=42`)
   - XGBoost (`n_estimators=250`, `max_depth=3`, `learning_rate=0.03`, `subsample=0.8`, `random_state=42`)
   - Voting Ensemble (`VotingClassifier` with `voting="soft"` combining all three models above)
4. **Cross-Validation:** Runs 5-fold stratified cross-validation (`StratifiedKFold(5, shuffle=True, random_state=42)`) on the training data only via `cross_val_predict(..., method="predict_proba")`. Models are ranked by CV PR-AUC (`average_precision_score`), and the top model is selected.
5. **Cost-Based Alert Threshold:** Sweeps thresholds from `0.05` to `0.94` (step `0.01`) on the selected model's out-of-fold training predictions to minimize `5 * FN + FP`. This **5:1 cost ratio is an assumption** (missing a churning customer is assumed to cost 5× more than sending an unnecessary retention offer).
6. **Final Evaluation & Saving:** Fits the selected pipeline on the training set, evaluates it on the held-out test set (ROC-AUC, PR-AUC, Recall, Precision, confusion matrix, ROC curve), computes top-10 feature importance using permutation importance on `X_test` (`scoring="roc_auc"`, `n_repeats=5`, `random_state=42`), and saves the pipeline, metadata, leaderboard, importances, and `X_test` sample to `churn_model.joblib`.

## Results
All figures below come directly from the executed `churn_notebook.ipynb` outputs and `churn_model.joblib`.

### 5-Fold Cross-Validation (Training Set)
| Model | CV ROC-AUC | CV PR-AUC |
| :--- | ---: | ---: |
| **XGBoost** *(selected)* | 0.8490 | **0.6662** |
| Voting Ensemble | 0.8495 | 0.6661 |
| Logistic Regression | 0.8456 | 0.6584 |
| Random Forest | 0.8446 | 0.6547 |

*(Values shown to 4 decimal places from `churn_model.joblib`; in the notebook print rounded to 3 decimals, XGBoost and Voting Ensemble both show `0.666` for CV PR-AUC, and XGBoost is selected because its unrounded score is higher.)*

### Held-Out Test Set (`XGBoost`, threshold = `0.17`)
| Metric | Value |
| :--- | ---: |
| ROC-AUC | 0.847 |
| PR-AUC | 0.663 |
| Recall | 0.880 |
| Precision | 0.459 |

### Top 10 Churn Drivers (Permutation Importance, ROC-AUC)
1. `Contract` — `0.0767`
2. `tenure` — `0.0547`
3. `InternetService` — `0.0102`
4. `MonthlyCharges` — `0.0056`
5. `OnlineSecurity` — `0.0054`
6. `TechSupport` — `0.0039`
7. `TotalCharges` — `0.0031`
8. `PaymentMethod` — `0.0029`
9. `MultipleLines` — `0.0022`
10. `PaperlessBilling` — `0.0017`

## App Features
Built with Streamlit in `app.py`, loading `churn_model.joblib` once via `@st.cache_resource` and providing a sidebar **Alert threshold** slider (`0.05`–`0.95`, step `0.01`, defaulting to the saved threshold `0.17`):

- **Check a customer:** Three-column form covering all 19 input features (numeric inputs for `tenure`, `MonthlyCharges`, and `TotalCharges` defaulting to the test-sample median and capped at `1.5×` its max; sorted dropdowns for the other 16 features). Displays the predicted churn risk percentage, a progress bar, and either a retention-offer alert or a no-action message.
- **Score a file:** Lets users download a 50-row sample CSV (`sample.csv`), upload a customer CSV, checks for missing required columns, coerces `TotalCharges` to numeric, adds `churn_risk` and `alert` columns, reports how many customers are flagged, sorts results from highest to lowest risk, and provides a `predictions.csv` download.
- **Model report:** Shows the selected model name, saved threshold, four test metric cards (ROC-AUC, PR-AUC, Recall, Precision), the CV leaderboard table, and a descending bar chart of the top 10 churn drivers (`st.bar_chart(..., sort=False)`).

## Project Structure
```text
.
├── app.py                 # Three-tab Streamlit web app
├── churn_notebook.ipynb   # EDA, CV model comparison, thresholding, evaluation, export
├── churn_model.joblib     # Saved pipeline, threshold, metrics, leaderboard, importances, X_test
├── requirements.txt       # Pinned Python dependencies
└── README.md              # Project overview and usage guide
```

## How to Run Locally
```bash
git clone https://github.com/Akasaka-Towa/Customer-Churn-Predictor.git
cd Customer-Churn-Predictor
pip install -r requirements.txt
streamlit run app.py
```

`requirements.txt` pins the exact versions used to serialize `churn_model.joblib` (`streamlit==1.52.2`, `pandas==2.3.3`, `numpy==2.3.5`, `scikit-learn==1.8.0`, `xgboost==3.5.0`, `joblib==1.5.3`, `matplotlib==3.10.8`, `seaborn==0.13.2`).

To re-run the notebook and regenerate `churn_model.joblib`:
```bash
pip install notebook
jupyter notebook churn_notebook.ipynb
```

## Deployment on Streamlit Community Cloud
1. Push `app.py`, `requirements.txt`, `churn_model.joblib`, and `churn_notebook.ipynb` to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and create a new app.
3. Select the repository `Akasaka-Towa/Customer-Churn-Predictor`, branch `main`, and main file `app.py`.
4. Deploy—Streamlit Community Cloud installs the pinned packages from `requirements.txt` and starts `app.py`.
