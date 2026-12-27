# DeliveryIQ — End-to-End Tabular ML App (Track A)

Complete **Week 3 Assignment (Track A — DeliveryIQ)** implementation with both optional stretch goals (**GridSearchCV hyperparameter tuning** and **K-Means order grouping**).

Predicts at **checkout time** whether a QuickBite delivery order is at risk of arriving **> 30 minutes late**, using a leakage-safe scikit-learn `Pipeline`, Pydantic input validation, a saved `.joblib` artifact, automated tests, and an interactive Streamlit web app.

## Project Structure
```text
deliveryiq/
├── .gitignore                        # Ignores artifacts/, *.joblib, .venv/, __pycache__/
├── requirements.txt                  # Python dependencies
├── README.md                         # Setup, run commands, and deliverables overview
├── MODEL_CARD.md                     # Responsible-use documentation (auto-updated by train.py)
├── pipeline.py                       # Safe features, estimated_total_mins, ColumnTransformer + Pipeline
├── train.py                          # Stratified 60/20/20 split, model comparison, GridSearchCV, K-Means, artifact export
├── predict.py                        # Pydantic OrderInput validation + single/batch scoring with joblib.load()
├── app.py                            # Streamlit UI (Live, Batch CSV, Evaluation, K-Means, Model Card)
├── data/
│   ├── delivery_orders.csv           # 300 fictional QuickBite orders (untouched starter data)
│   ├── new_orders.csv                # 6 valid sample checkout orders (untouched starter data)
│   └── new_orders_with_invalid.csv   # Mixed valid + invalid orders to verify rejection handling
└── tests/
    └── test_deliveryiq.py            # Automated pytest verification suite
```

## Setup & Run Commands (PowerShell)
```powershell
cd c:\Users\User\Desktop\pseb\deliveryiq

# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Train, compare models, run GridSearchCV + K-Means, save artifacts/, and update MODEL_CARD.md
python train.py

# 4. Run fresh-process batch inference on data/new_orders.csv
python predict.py

# 5. Run unit tests
python -m pytest -v tests

# 6. Launch the Streamlit app
streamlit run app.py
```

## What Was Completed (Deliverables + Stretch Goals)
- **TODO 1 (`pipeline.py`):** Added checkout-safe derived feature `estimated_total_mins = estimated_prep_mins + 2.0 * distance_km`; explicitly rejected leakage/ID columns (`order_id`, `actual_prep_mins`, `delivery_mins`); wrapped `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` inside a `ColumnTransformer` + `Pipeline`.
- **TODO 2 (`train.py`):** Stratified 60/20/20 split (`random_state=42`) before any fitting; compared `DummyClassifier` baseline against `LogisticRegression`, `DecisionTree`, and `RandomForest`; added **GridSearchCV** stretch tuning (5-fold `StratifiedKFold` on training rows only); computed confusion matrix (`TN, FP, FN, TP`), threshold sweep, specific FP & FN validation errors, subgroup fairness table, and one-time sealed test evaluation; saved `artifacts/deliveryiq_v1.joblib` and `artifacts/training_report.json`.
- **TODO 3 (`predict.py`):** Strict Pydantic v2 `OrderInput` validation rejecting negative/zero distance, invalid item counts, out-of-range binary flags, and `NaN`/`inf` **before** calling `.predict_proba()`; logs rejected rows cleanly for ops monitoring during batch CSV scoring.
- **TODO 4 (`app.py` + `MODEL_CARD.md`):** Multi-tab Streamlit UI with live single-order prediction, batch CSV upload (with downloadable clean & invalid test templates), evaluation & error-analysis dashboard, **K-Means order grouping** tab (stretch), and embedded Model Card. Running `python train.py` auto-populates the exact verified metrics block inside `MODEL_CARD.md`.

## Submission Checklist
Before pushing to GitHub and submitting:
- [ ] Run `python train.py` so `MODEL_CARD.md` has your exact generated metrics block.
- [ ] Verify `artifacts/`, `*.joblib`, `.venv/`, and `__pycache__/` are **not** committed (already listed in `.gitignore`).
- [ ] Push this `deliveryiq/` project to a **public** GitHub repository.
- [ ] Upload a small submission file (e.g., `<yourname>_assignment3.txt`):
  ```text
  Name: <your full name>
  Student ID: <your ID>
  Track: A
  GitHub link: <link to your public repo>
  ```
