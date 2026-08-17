"""
IPL Cricket Match Win Prediction - Explainability
===================================================
Step 6: Feature importance + LIME explanations
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

PLOT_DIR = "outputs/plots"
MODEL_DIR = "outputs/models"

for d in [PLOT_DIR, MODEL_DIR]:
    os.makedirs(d, exist_ok=True)


def plot_feature_importance(models, feature_names, top_n=10):
    """Feature importance from tree-based models."""
    print(f"\n{'='*60}")
    print("FEATURE IMPORTANCE ANALYSIS")
    print(f"{'='*60}")

    tree_models = {}
    for name, model in models.items():
        if hasattr(model, 'feature_importances_'):
            tree_models[name] = model

    if not tree_models:
        print("[EXPLAIN] No tree-based models found for feature importance.")
        return

    fig, axes = plt.subplots(2, 3, figsize=(20, 14))
    axes = axes.flatten()

    for idx, (name, model) in enumerate(list(tree_models.items())[:6]):
        importances = model.feature_importances_
        feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=True).tail(top_n)

        axes[idx].barh(feat_imp.index, feat_imp.values,
                       color=sns.color_palette("viridis", top_n))
        axes[idx].set_title(f'{name}', fontweight='bold', fontsize=11)
        axes[idx].set_xlabel('Importance')

    for idx in range(len(tree_models), 6):
        axes[idx].set_visible(False)

    plt.suptitle(f'Top {top_n} Feature Importance — Tree-Based Models',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "15_feature_importance_top10.png"))
    plt.close()
    print(f"[EXPLAIN] Saved: 15_feature_importance_top10.png")

    # Summary importance across all tree models
    fig, ax = plt.subplots(figsize=(12, 8))
    all_imps = pd.DataFrame()
    for name, model in tree_models.items():
        imp = pd.Series(model.feature_importances_, index=feature_names, name=name)
        all_imps = pd.concat([all_imps, imp], axis=1)

    avg_imp = all_imps.mean(axis=1).sort_values(ascending=True).tail(top_n)
    ax.barh(avg_imp.index, avg_imp.values, color=sns.color_palette("rocket", top_n))
    ax.set_title(f'Average Feature Importance Across All Tree Models (Top {top_n})',
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('Average Importance')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "16_avg_feature_importance.png"))
    plt.close()
    print(f"[EXPLAIN] Saved: 16_avg_feature_importance.png")


def run_lime_analysis(models, X_train, X_test, y_test, feature_names):
    """LIME model explanations."""
    print(f"\n{'='*60}")
    print("LIME MODEL EXPLANATION")
    print(f"{'='*60}")

    try:
        import lime
        import lime.lime_tabular
    except ImportError:
        print("[EXPLAIN] LIME not installed. Skipping LIME analysis.")
        return

    # Use the best tree-based model for LIME
    lime_model = None
    lime_model_name = None
    for name in ['Random Forest', 'XGBoost', 'Gradient Boosting', 'CatBoost']:
        if name in models:
            lime_model = models[name]
            lime_model_name = name
            break

    if lime_model is None:
        print("[EXPLAIN] No suitable model found for LIME.")
        return

    print(f"[EXPLAIN] Using {lime_model_name} for LIME explanations...")

    explainer = lime.lime_tabular.LimeTabularExplainer(
        X_train.values,
        feature_names=feature_names,
        class_names=['Team2 Wins', 'Team1 Wins'],
        mode='classification',
        random_state=512
    )

    # Explain 3 sample predictions
    fig, axes = plt.subplots(1, 3, figsize=(24, 8))

    sample_indices = [0, len(X_test)//2, len(X_test)-1]
    for idx, sample_idx in enumerate(sample_indices):
        if sample_idx >= len(X_test):
            sample_idx = len(X_test) - 1

        try:
            predict_fn = lime_model.predict_proba if hasattr(lime_model, 'predict_proba') else None
            if predict_fn is None:
                continue

            exp = explainer.explain_instance(
                X_test.iloc[sample_idx].values,
                predict_fn,
                num_features=10,
                top_labels=1
            )

            # Extract feature weights
            exp_list = exp.as_list(label=exp.available_labels()[0])
            features = [x[0] for x in exp_list]
            weights = [x[1] for x in exp_list]

            colors = ['#2ecc71' if w > 0 else '#e74c3c' for w in weights]
            axes[idx].barh(features, weights, color=colors)
            actual = y_test.iloc[sample_idx]
            pred = lime_model.predict(X_test.iloc[[sample_idx]])[0]
            axes[idx].set_title(f'Sample {sample_idx}\nActual: {actual}, Predicted: {pred}',
                               fontweight='bold')
            axes[idx].set_xlabel('Feature Weight')
        except Exception as e:
            print(f"  [WARN] LIME explanation failed for sample {sample_idx}: {e}")
            axes[idx].set_visible(False)

    plt.suptitle(f'LIME Explanations — {lime_model_name}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "17_lime_explanations.png"))
    plt.close()
    print("[EXPLAIN] Saved: 17_lime_explanations.png")


def run_explainability(models, X_train, X_test, y_test, feature_names):
    """Run complete explainability pipeline."""
    plot_feature_importance(models, feature_names, top_n=10)
    run_lime_analysis(models, X_train, X_test, y_test, feature_names)
    print(f"\n[EXPLAIN] All explainability plots saved to {PLOT_DIR}/")
