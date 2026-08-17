# IPL Match Prediction: Results and Analysis

Based on the modeling and evaluation conducted in this project, here is a clear summary of the results and the corresponding analysis.

## 1. Overall Model Performance

The project evaluated a wide array of Machine Learning (ML), Deep Learning (FFN), and Sequential (LSTM) models. The top-performing models based on predictive accuracy are:

| Rank | Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **SGD (Lasso/L1)** | **78.74%** | **79.15%** | **78.74%** | **78.31%** | **0.8336** |
| 2 | SGD (ElasticNet) | 77.17% | 77.29% | 77.17% | 76.82% | 0.8280 |
| 3 | FFN (Deep Learning) | 76.38% | - | - | - | - |
| 4 | Logistic Regression | 75.59% | 75.49% | 75.59% | 75.42% | 0.8308 |
| 5 | Ridge Classifier | 75.59% | 75.49% | 75.59% | 75.50% | 0.8273 |
| 6 | LSTM (Bi-LSTM + Attention) | 73.17% | - | - | - | - |
| 7 | CatBoost (Tuned) | 72.44% | 72.30% | 72.44% | 72.14% | 0.8081 |

## 2. Key Analytical Insights

### A. Simplicity and Regularization Win
The most striking finding is that **Stochastic Gradient Descent (SGD) with L1 (Lasso) regularization outperformed all complex models**, including Deep Neural Networks, LSTMs, and advanced tree-ensembles like XGBoost or CatBoost. 
* **Why?** L1 regularization effectively performs feature selection by shrinking less important feature coefficients to zero. This implies that the IPL dataset has a high degree of noise or irrelevant features, and isolating only the most critical linear relationships yields the best generalization.

### B. Linear Models over Tree Ensembles
Classic linear models (Logistic Regression, Ridge) scored around **75.59%**, significantly higher than powerful tree-based models like Random Forest (~70%), XGBoost (~70.8%), and LightGBM (~70.8%).
* **Analysis:** This indicates that the fundamental relationships determining an IPL match outcome in this engineered dataset are primarily linear and additive rather than highly non-linear or deeply interactive (which trees are better at capturing).

### C. Deep Learning and Sequential Modeling
* **Feed Forward Network (FFN):** Achieved an impressive **76.38%**, making it the 3rd best model. It successfully learned representations but still couldn't surpass the aggressively regularized SGD.
* **LSTM (Bi-LSTM + Attention):** Reached **73.17%**. While it attempted to capture the sequential/historical momentum of teams, the tabular, match-by-match nature of the data likely limited the LSTM's potential compared to what simple static features provide.

## 3. Explainability & Visualizations

The rich set of plots generated in the `outputs/plots/` directory provides deeper context:
* **SHAP & LIME Interpretability:** The generated SHAP summary and LIME explanations (`17_lime_explanations.png`, `21_shap_summary.png`) help decode *why* the SGD model makes specific predictions, highlighting the most influential features (likely toss decisions, venue effects, and recent team forms).
* **Confusion Matrices & ROC Curves:** The curves (`20_roc_curves.png`) confirm the robustness of the SGD model, showing an excellent balance between True Positive and False Positive rates (ROC-AUC of 0.8336).

## Conclusion
The analysis strongly advocates for deploying the **SGD (Lasso/L1) model** for production. It offers the best accuracy (nearly 79%), operates exceptionally fast (being a linear model), and its L1 penalty makes it highly interpretable by focusing only on the most critical match parameters.
