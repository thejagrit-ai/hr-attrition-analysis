PROJECT SHOWCASE — HR Attrition Prediction
=========================================

Use this short document to copy-ready bullets for your resume, LinkedIn, or portfolio page.

- Title: HR Attrition Prediction — Employee Risk Segmentation
- Role: Data Analyst / ML Engineer (end-to-end project)
- Technologies: Python, pandas, scikit-learn, matplotlib, seaborn, joblib, Jupyter
- Dataset: Internal-style HR dataset (311 employees, 36 features)
- Scope: Data cleaning & feature engineering, exploratory analysis, model comparison (6 models), risk tiering, simple inference API
- Measurable outcome: Best model ROC-AUC ≈ 0.997; end-to-end pipeline reproduces EDA, model training, and scoring

Suggested resume bullets (short):

- Developed an end-to-end HR analytics pipeline to predict employee attrition using Python, pandas, and scikit-learn; achieved ROC-AUC ~0.997 on a held-out test set.
- Engineered domain-specific features (tenure, salary bands, engagement flags) and compared six classification models with stratified cross-validation.
- Built a production-ready inference utility and risk segmentation dashboard to prioritize retention actions, demonstrating clear business ROI.

Interview talking points (expandable):

- Walk through one example feature you engineered, why it matters (e.g., DaysSinceLastReview), and how you validated its predictive value.
- Explain how you prevented data leakage (which columns were removed and why) and how you validated model performance (stratified CV, held-out test set).
- Discuss deployment considerations: how the model is serialized (`joblib`), how categorical encoders are handled, and how unseen categories are surfaced to callers.

Files to show during interview:

- `notebooks/HR_Attrition_Analysis.ipynb` — narrative walkthrough with charts and code
- `src/data_preprocessing.py` — feature engineering and encoder persistence
- `src/model_training.py` — model comparison, cross-validation, and evaluation
- `src/predict.py` — inference utility for scoring new employee records

Copy these bullets into your resume/project page and tweak numbers to reflect your own contributions.
