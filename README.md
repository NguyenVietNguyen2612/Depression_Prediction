# Depression Risk Prediction (Tabular ML & Deployment)

End-to-end tabular Machine Learning pipeline for predicting depression risk on the **Kaggle Playground Series S4E11 — Exploring Mental Health Data** dataset, covering exploratory data analysis, structured missing-value handling, feature engineering, imbalanced learning, hyperparameter optimization, error-overlap analysis, and real-time web deployment.

---

## Key Highlights

- **Dataset:** 19 demographic, behavioral, and lifestyle features with an imbalanced binary target (**81.8%** No Depression vs. **18.2%** Depression).
- **Structured Missingness Handling:** Identified mutually exclusive null patterns between `Student` features (academic pressure, CGPA, study satisfaction) and `Working Professional` features (profession, work pressure, job satisfaction).
- **Imbalanced Learning:** Applied **1:4 class weighting** and prioritized **Recall** (to minimize missed positive cases) alongside **F1-score** and **ROC-AUC**.
- **Hyperparameter Optimization:** Combined **Random Search** with **Bayesian Optimization (TPE)** for CatBoost and LightGBM.
- **Error-Overlap Analysis:** Tested a Logistic Regression Stacking Ensemble on top of tuned CatBoost and LightGBM, finding **~90% error overlap** (2,156 shared errors out of 2,375 stacking errors), which confirmed correlated base-learner errors and justified deploying the standalone tuned **CatBoost** model.

---

## Model Evaluation (80/20 Train–Test Split)

| Model | Split | Accuracy | Recall | F1-score | Precision | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CatBoost (Tuned)** | Train | 0.9139 | 0.9324 | 0.7971 | 0.6961 | — |
| **CatBoost (Tuned)** | **Test** | **0.9159** | **0.9325** | **0.8021** | **0.7037** | **0.975** |
| **LightGBM (Tuned)** | Train | 0.9115 | 0.9358 | 0.7932 | 0.6883 | — |
| **LightGBM (Tuned)** | Test | 0.9112 | 0.9304 | 0.7929 | 0.6909 | — |

---

## Repository Structure

```text
├── Phân tích dữ liệu (EDA).ipynb                     # Exploratory data analysis & missingness patterns
├── Tiền_xử_lý_dữ_liệu.ipynb                          # Data cleaning & preprocessing
├── Feature_Engineering.ipynb                         # Correlation, statistical tests & model-based selection
├── Huấn_luyện_đánh_giá_tinh_chỉnh_mô_hình.ipynb      # CatBoost & LightGBM training + Random/TPE tuning
├── EnsembleModel.ipynb                               # Stacking ensemble & error-overlap analysis
├── Deploymodel_webapp/
│   ├── app.py                                        # Streamlit probability & risk-tier web app
│   └── catboost_tuned_model.cbm                      # Serialized tuned CatBoost model
├── reportfinal.docx                                  # Full technical report
└── Báo_cáo_đồ_án.pptx                                # Presentation slides
```

---

## Running the Web App

```bash
pip install streamlit pandas catboost
streamlit run Deploymodel_webapp/app.py
```

The Streamlit interface outputs predicted depression risk probability along with qualitative risk levels (Low / Medium / High).
