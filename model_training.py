"""
IPL Cricket Match Win Prediction - Enhanced Model Training
============================================================
14 ML Models + Ensembles + Hyperparameter Tuning + Cross-Validation + SHAP
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier,
    VotingClassifier, StackingClassifier, ExtraTreesClassifier,
    BaggingClassifier
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
from sklearn.model_selection import (
    cross_val_score, StratifiedKFold, GridSearchCV
)

from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings('ignore')

PLOT_DIR = "outputs/plots"
MODEL_DIR = "outputs/models"
RESULT_DIR = "outputs/results"

for d in [PLOT_DIR, MODEL_DIR, RESULT_DIR]:
    os.makedirs(d, exist_ok=True)


def get_models():
    """Define all 14+ ML models with optimized defaults."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=3000, C=0.3, solver='lbfgs',
                                                   random_state=512),
        "Ridge Classifier": RidgeClassifier(alpha=0.3, random_state=512),
        "SGD (Lasso/L1)": SGDClassifier(loss='log_loss', penalty='l1', alpha=0.003,
                                        max_iter=3000, random_state=512),
        "SGD (ElasticNet)": SGDClassifier(loss='log_loss', penalty='elasticnet',
                                          alpha=0.003, l1_ratio=0.3,
                                          max_iter=3000, random_state=512),
        "KNN": KNeighborsClassifier(n_neighbors=9, weights='distance', metric='minkowski'),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_split=20,
                                                min_samples_leaf=8, random_state=512),
        "Extra Trees": ExtraTreesClassifier(n_estimators=300, max_depth=12,
                                            min_samples_split=8, min_samples_leaf=3,
                                            random_state=512),
        "Random Forest": RandomForestClassifier(n_estimators=500, max_depth=10,
                                                min_samples_split=12,
                                                min_samples_leaf=5,
                                                random_state=512),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=400,
                                                        learning_rate=0.05,
                                                        max_depth=4,
                                                        subsample=0.8,
                                                        min_samples_leaf=5,
                                                        random_state=512),
        "AdaBoost": AdaBoostClassifier(n_estimators=250, learning_rate=0.3,
                                       random_state=512),
        "Bagging": BaggingClassifier(n_estimators=300, max_samples=0.8,
                                     max_features=0.9, random_state=512),
        "SVC": SVC(kernel='rbf', C=5, gamma='scale', probability=True,
                   random_state=512),
        "XGBoost": XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=4,
                                 subsample=0.8, colsample_bytree=0.8,
                                 reg_alpha=0.1, reg_lambda=1.0,
                                 min_child_weight=3,
                                 random_state=512, eval_metric='logloss',
                                 use_label_encoder=False, verbosity=0,
                                 n_jobs=-1, tree_method='hist'),
        "LightGBM": LGBMClassifier(n_estimators=250, learning_rate=0.05,
                                    max_depth=4, num_leaves=20,
                                    subsample=0.8, colsample_bytree=0.8,
                                    reg_alpha=0.1, reg_lambda=1.0,
                                    min_child_weight=3,
                                    random_state=512, verbose=-1),
        "CatBoost": CatBoostClassifier(iterations=600, learning_rate=0.05,
                                       depth=4, random_state=512, verbose=0,
                                       l2_leaf_reg=5,
                                       early_stopping_rounds=50),
    }
    return models


def hyperparameter_tuning(X_train, y_train):
    """Hyperparameter tuning for top models using RandomizedSearchCV."""
    print(f"\n{'='*60}")
    print("HYPERPARAMETER TUNING (RandomizedSearchCV)")
    print(f"{'='*60}")

    from sklearn.model_selection import RandomizedSearchCV
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=512)
    tuned_models = {}

    # XGBoost tuning
    print("\n[TUNE] Tuning XGBoost...")
    xgb_params = {
        'n_estimators': [300, 500, 700],
        'max_depth': [3, 4, 5, 6],
        'learning_rate': [0.01, 0.03, 0.05, 0.1],
        'subsample': [0.7, 0.8, 0.9],
        'colsample_bytree': [0.6, 0.7, 0.8, 0.9],
        'min_child_weight': [1, 3, 5],
        'reg_alpha': [0, 0.05, 0.1, 0.5],
        'reg_lambda': [0.5, 1.0, 2.0],
    }
    xgb_search = RandomizedSearchCV(
        XGBClassifier(random_state=512, eval_metric='logloss', use_label_encoder=False,
                      verbosity=0, n_jobs=-1, tree_method='hist'),
        xgb_params, cv=cv, scoring='accuracy', n_jobs=1, verbose=0,
        n_iter=20, random_state=512
    )
    xgb_search.fit(X_train, y_train)
    tuned_models['XGBoost (Tuned)'] = xgb_search.best_estimator_
    print(f"  Best XGB params: {xgb_search.best_params_}")
    print(f"  Best XGB CV accuracy: {xgb_search.best_score_:.4f}")

    # LightGBM tuning
    print("\n[TUNE] Tuning LightGBM...")
    lgb_params = {
        'n_estimators': [300, 500, 700],
        'max_depth': [3, 4, 5, 6],
        'learning_rate': [0.01, 0.03, 0.05, 0.1],
        'num_leaves': [15, 20, 31, 50],
        'min_child_weight': [1, 3, 5],
        'subsample': [0.7, 0.8, 0.9],
        'colsample_bytree': [0.6, 0.7, 0.8, 0.9],
    }
    lgb_search = RandomizedSearchCV(
        LGBMClassifier(random_state=512, verbose=-1),
        lgb_params, cv=cv, scoring='accuracy', n_jobs=-1, verbose=0,
        n_iter=60, random_state=512
    )
    lgb_search.fit(X_train, y_train)
    tuned_models['LightGBM (Tuned)'] = lgb_search.best_estimator_
    print(f"  Best LGB params: {lgb_search.best_params_}")
    print(f"  Best LGB CV accuracy: {lgb_search.best_score_:.4f}")

    # GradientBoosting tuning
    print("\n[TUNE] Tuning Gradient Boosting...")
    gb_params = {
        'n_estimators': [200, 400, 600],
        'max_depth': [3, 4, 5],
        'learning_rate': [0.01, 0.03, 0.05, 0.1],
        'subsample': [0.7, 0.8, 0.9],
        'min_samples_leaf': [3, 5, 8],
    }
    gb_search = RandomizedSearchCV(
        GradientBoostingClassifier(random_state=512),
        gb_params, cv=cv, scoring='accuracy', n_jobs=-1, verbose=0,
        n_iter=40, random_state=512
    )
    gb_search.fit(X_train, y_train)
    tuned_models['Gradient Boosting (Tuned)'] = gb_search.best_estimator_
    print(f"  Best GB params: {gb_search.best_params_}")
    print(f"  Best GB CV accuracy: {gb_search.best_score_:.4f}")

    # CatBoost tuning (NEW)
    print("\n[TUNE] Tuning CatBoost...")
    cb_params = {
        'iterations': [400, 600, 800],
        'depth': [3, 4, 5, 6],
        'learning_rate': [0.01, 0.03, 0.05, 0.1],
        'l2_leaf_reg': [1, 3, 5, 7],
    }
    cb_search = RandomizedSearchCV(
        CatBoostClassifier(random_state=512, verbose=0, early_stopping_rounds=50),
        cb_params, cv=cv, scoring='accuracy', n_jobs=-1, verbose=0,
        n_iter=30, random_state=512
    )
    cb_search.fit(X_train, y_train)
    tuned_models['CatBoost (Tuned)'] = cb_search.best_estimator_
    print(f"  Best CB params: {cb_search.best_params_}")
    print(f"  Best CB CV accuracy: {cb_search.best_score_:.4f}")

    return tuned_models


def build_ensembles(X_train, y_train, base_models):
    """Build ensemble models using best available (tuned) models."""
    print(f"\n{'='*60}")
    print("ENSEMBLE MODEL BUILDING (ENHANCED)")
    print(f"{'='*60}")

    ensembles = {}

    # Prefer tuned models where available
    def get_best(name):
        tuned = f"{name} (Tuned)"
        return base_models.get(tuned, base_models.get(name))

    # Voting Classifier (soft voting with weights based on model strength)
    print("[ENS] Building Weighted Voting Classifier...")
    voting_estimators = []
    voting_weights = []
    model_priority = [
        ('XGBoost (Tuned)', 3), ('LightGBM (Tuned)', 3),
        ('Gradient Boosting (Tuned)', 3), ('CatBoost (Tuned)', 3),
        ('XGBoost', 2), ('LightGBM', 2), ('Random Forest', 2),
        ('Gradient Boosting', 2), ('CatBoost', 2),
    ]
    for name, weight in model_priority:
        if name in base_models:
            safe_name = name.lower().replace(' ', '_').replace('(', '').replace(')', '')
            voting_estimators.append((safe_name, base_models[name]))
            voting_weights.append(weight)
        if len(voting_estimators) >= 5:
            break

    if len(voting_estimators) >= 3:
        voting = VotingClassifier(
            estimators=voting_estimators, voting='soft',
            weights=voting_weights[:len(voting_estimators)]
        )
        voting.fit(X_train, y_train)
        ensembles['Voting Ensemble'] = voting

    # Stacking Classifier (use tuned models as base)
    print("[ENS] Building Stacking Classifier...")
    stack_estimators = []
    for name in ['XGBoost (Tuned)', 'LightGBM (Tuned)', 'CatBoost (Tuned)',
                 'Random Forest', 'Gradient Boosting (Tuned)']:
        if name in base_models:
            safe_name = name.lower().replace(' ', '_').replace('(', '').replace(')', '')
            stack_estimators.append((safe_name, base_models[name]))
        if len(stack_estimators) >= 4:
            break

    if len(stack_estimators) >= 2:
        stacking = StackingClassifier(
            estimators=stack_estimators,
            final_estimator=LogisticRegression(max_iter=3000, C=0.5),
            cv=5, passthrough=False
        )
        stacking.fit(X_train, y_train)
        ensembles['Stacking Ensemble'] = stacking

    return ensembles


def cross_validate_models(models, X_train, y_train, n_folds=10):
    """K-Fold cross-validation for all models."""
    print(f"\n{'='*60}")
    print(f"{n_folds}-FOLD CROSS-VALIDATION")
    print(f"{'='*60}")

    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=512)
    cv_results = []

    for name, model in models.items():
        try:
            scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy', n_jobs=-1)
            cv_results.append({
                'Model': name,
                'CV_Mean': round(scores.mean(), 4),
                'CV_Std': round(scores.std(), 4),
                'CV_Min': round(scores.min(), 4),
                'CV_Max': round(scores.max(), 4),
            })
            print(f"  {name:30s} | Mean: {scores.mean():.4f} +/- {scores.std():.4f} | Range: [{scores.min():.4f}, {scores.max():.4f}]")
        except Exception as e:
            print(f"  {name:30s} | ERROR: {e}")

    cv_df = pd.DataFrame(cv_results).sort_values('CV_Mean', ascending=False)
    cv_df.to_csv(os.path.join(RESULT_DIR, "cross_validation_results.csv"), index=False)
    print(f"\n[CV] Saved: cross_validation_results.csv")

    # Plot CV results
    plot_cv_results(cv_df)
    return cv_df


def plot_cv_results(cv_df):
    """Plot cross-validation comparison."""
    fig, ax = plt.subplots(figsize=(14, 8))
    x = np.arange(len(cv_df))

    bars = ax.barh(cv_df['Model'], cv_df['CV_Mean'],
                   xerr=cv_df['CV_Std'], color=sns.color_palette("viridis", len(cv_df)),
                   capsize=3, edgecolor='white', linewidth=0.5)

    ax.set_xlabel('Cross-Validation Accuracy', fontsize=12)
    ax.set_title('10-Fold Cross-Validation Accuracy (Mean +/- Std)', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1)
    ax.invert_yaxis()

    for bar, mean, std in zip(bars, cv_df['CV_Mean'], cv_df['CV_Std']):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                f'{mean:.2%} +/- {std:.2%}', va='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "19_cross_validation.png"), dpi=200)
    plt.close()
    print("[CV] Saved: 19_cross_validation.png")


def train_and_evaluate(X_train, X_test, y_train, y_test):
    """Train all models and collect metrics."""
    print(f"\n{'='*60}")
    print("ML MODEL TRAINING & EVALUATION")
    print(f"{'='*60}")

    models = get_models()
    results = []
    trained_models = {}

    for name, model in models.items():
        print(f"\n--- Training: {name} ---")
        try:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            trained_models[name] = model

            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

            try:
                if hasattr(model, 'predict_proba'):
                    y_prob = model.predict_proba(X_test)[:, 1]
                elif hasattr(model, 'decision_function'):
                    y_prob = model.decision_function(X_test)
                else:
                    y_prob = y_pred.astype(float)
                auc = roc_auc_score(y_test, y_prob)
            except Exception:
                auc = 0.0

            results.append({
                'Model': name, 'Accuracy': round(acc, 4),
                'Precision': round(prec, 4), 'Recall': round(rec, 4),
                'F1-Score': round(f1, 4), 'ROC-AUC': round(auc, 4),
            })

            print(f"  Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")

            model_path = os.path.join(MODEL_DIR, f"{name.replace(' ', '_').replace('/', '_').replace('(', '').replace(')', '')}.pkl")
            joblib.dump(model, model_path)

        except KeyboardInterrupt:
            print(f"  [ERROR] {name}: training was interrupted by user or system. Skipping model.")
            continue
        except Exception as e:
            print(f"  [ERROR] {name}: {e}")

    # Hyperparameter tuning
    tuned_models = hyperparameter_tuning(X_train, y_train)
    for name, model in tuned_models.items():
        y_pred = model.predict(X_test)
        trained_models[name] = model
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        try:
            auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        except Exception:
            auc = 0.0
        results.append({
            'Model': name, 'Accuracy': round(acc, 4),
            'Precision': round(prec, 4), 'Recall': round(rec, 4),
            'F1-Score': round(f1, 4), 'ROC-AUC': round(auc, 4),
        })
        print(f"\n{name}: Acc={acc:.4f} | AUC={auc:.4f}")
        model_path = os.path.join(MODEL_DIR, f"{name.replace(' ', '_').replace('/', '_').replace('(', '').replace(')', '')}.pkl")
        joblib.dump(model, model_path)

    # Ensembles
    ensembles = build_ensembles(X_train, y_train, trained_models)
    for name, model in ensembles.items():
        y_pred = model.predict(X_test)
        trained_models[name] = model
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        try:
            auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        except Exception:
            auc = 0.0
        results.append({
            'Model': name, 'Accuracy': round(acc, 4),
            'Precision': round(prec, 4), 'Recall': round(rec, 4),
            'F1-Score': round(f1, 4), 'ROC-AUC': round(auc, 4),
        })
        print(f"\n{name}: Acc={acc:.4f} | AUC={auc:.4f}")
        model_path = os.path.join(MODEL_DIR, f"{name.replace(' ', '_').replace('/', '_').replace('(', '').replace(')', '')}.pkl")
        joblib.dump(model, model_path)

    results_df = pd.DataFrame(results).sort_values('Accuracy', ascending=False)
    return results_df, trained_models


def plot_model_comparison(results_df):
    """Plot model accuracy comparison."""
    print("\n[ML] Plotting model comparison...")

    # Accuracy bar chart
    fig, ax = plt.subplots(figsize=(16, 10))
    results_sorted = results_df.sort_values('Accuracy', ascending=True)
    colors = ['#e74c3c' if 'Tuned' in m or 'Ensemble' in m else '#3498db'
              for m in results_sorted['Model']]
    bars = ax.barh(results_sorted['Model'], results_sorted['Accuracy'], color=colors,
                   edgecolor='white', linewidth=0.5)
    ax.set_xlabel('Accuracy', fontsize=12)
    ax.set_title('All Models Accuracy Comparison (Blue=Base, Red=Tuned/Ensemble)',
                 fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1)
    ax.axvline(x=0.66, color='gray', linestyle='--', alpha=0.5, label='Old Baseline (66%)')

    for bar, acc in zip(bars, results_sorted['Accuracy']):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                f'{acc:.2%}', va='center', fontweight='bold', fontsize=9)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "09_ml_accuracy_comparison.png"), dpi=200)
    plt.close()

    # Multi-metric
    fig, ax = plt.subplots(figsize=(20, 10))
    top_models = results_df.head(10)
    x = np.arange(len(top_models))
    width = 0.15
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6']
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        ax.bar(x + i * width, top_models[metric], width, label=metric, color=color, alpha=0.85)
    ax.set_ylabel('Score')
    ax.set_title('Top 10 Models - All Metrics', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(top_models['Model'], rotation=45, ha='right', fontsize=9)
    ax.legend()
    ax.set_ylim(0, 1.1)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "10_ml_multi_metric.png"), dpi=200)
    plt.close()
    print("[ML] Saved: 09, 10")


def plot_roc_curves(models, X_test, y_test):
    """ROC curves for all models."""
    print("[ML] Plotting ROC curves...")
    fig, ax = plt.subplots(figsize=(12, 10))
    colors = sns.color_palette("husl", len(models))

    for (name, model), color in zip(models.items(), colors):
        try:
            if hasattr(model, 'predict_proba'):
                y_prob = model.predict_proba(X_test)[:, 1]
            elif hasattr(model, 'decision_function'):
                y_prob = model.decision_function(X_test)
            else:
                continue
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            auc = roc_auc_score(y_test, y_prob)
            ax.plot(fpr, tpr, color=color, linewidth=1.5, label=f'{name} (AUC={auc:.3f})')
        except Exception:
            pass

    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves - All Models', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "20_roc_curves.png"), dpi=200)
    plt.close()
    print("[ML] Saved: 20_roc_curves.png")


def plot_confusion_matrices(models, X_test, y_test):
    """Confusion matrices for top models."""
    print("[ML] Plotting confusion matrices...")
    top_names = list(models.keys())[:8]
    rows = 2
    cols = 4
    fig, axes = plt.subplots(rows, cols, figsize=(24, 12))
    axes = axes.flatten()

    for idx, name in enumerate(top_names):
        try:
            model = models[name]
            y_pred = model.predict(X_test)
            cm = confusion_matrix(y_test, y_pred)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                        xticklabels=['T2 Win', 'T1 Win'],
                        yticklabels=['T2 Win', 'T1 Win'])
            acc = accuracy_score(y_test, y_pred)
            axes[idx].set_title(f'{name}\n(Acc: {acc:.2%})', fontweight='bold', fontsize=10)
            axes[idx].set_ylabel('Actual')
            axes[idx].set_xlabel('Predicted')
        except Exception:
            axes[idx].set_visible(False)

    for idx in range(len(top_names), rows * cols):
        axes[idx].set_visible(False)

    plt.suptitle('Confusion Matrices - Top Models', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "11_confusion_matrices.png"), dpi=200)
    plt.close()
    print("[ML] Saved: 11_confusion_matrices.png")


def run_shap_analysis(models, X_train, X_test, feature_names):
    """SHAP explainability analysis."""
    print(f"\n{'='*60}")
    print("SHAP EXPLAINABILITY ANALYSIS")
    print(f"{'='*60}")

    try:
        import shap

        # Use XGBoost or LightGBM for SHAP
        shap_model = None
        model_name = None
        for name in ['XGBoost (Tuned)', 'XGBoost', 'LightGBM (Tuned)', 'LightGBM']:
            if name in models:
                shap_model = models[name]
                model_name = name
                break

        if shap_model is None:
            print("[SHAP] No suitable model found.")
            return

        print(f"[SHAP] Using {model_name}")

        explainer = shap.TreeExplainer(shap_model)
        shap_values = explainer.shap_values(X_test)

        # Summary plot
        fig, ax = plt.subplots(figsize=(12, 10))
        shap.summary_plot(shap_values, X_test, feature_names=feature_names,
                          show=False, max_display=15)
        plt.title(f'SHAP Summary Plot - {model_name}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, "21_shap_summary.png"), dpi=200, bbox_inches='tight')
        plt.close()
        print("[SHAP] Saved: 21_shap_summary.png")

        # Bar plot
        fig, ax = plt.subplots(figsize=(12, 8))
        shap.summary_plot(shap_values, X_test, feature_names=feature_names,
                          plot_type="bar", show=False, max_display=15)
        plt.title(f'SHAP Feature Importance - {model_name}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, "22_shap_importance.png"), dpi=200, bbox_inches='tight')
        plt.close()
        print("[SHAP] Saved: 22_shap_importance.png")

    except Exception as e:
        print(f"[SHAP] Error: {e}")


def export_ieee_results(results_df, cv_df=None):
    """Export IEEE-ready results."""
    print(f"\n{'='*60}")
    print("IEEE PAPER EXPORT")
    print(f"{'='*60}")

    # Full results CSV
    results_df.to_csv(os.path.join(RESULT_DIR, "ml_model_results.csv"), index=False)

    # LaTeX table
    latex = results_df.to_latex(index=False, float_format=lambda x: f'{x:.4f}',
                                caption='Machine Learning Model Performance Comparison',
                                label='tab:ml_results')
    with open(os.path.join(RESULT_DIR, "ml_results_table.tex"), 'w') as f:
        f.write(latex)
    print("[IEEE] Saved: ml_results_table.tex")

    if cv_df is not None:
        cv_latex = cv_df.to_latex(index=False, float_format=lambda x: f'{x:.4f}',
                                  caption='K-Fold Cross-Validation Results',
                                  label='tab:cv_results')
        with open(os.path.join(RESULT_DIR, "cv_results_table.tex"), 'w') as f:
            f.write(cv_latex)
        print("[IEEE] Saved: cv_results_table.tex")

    # Classification reports for top 3 models
    print("[IEEE] Results exported successfully.")


def save_results(results_df):
    """Save results."""
    results_df.to_csv(os.path.join(RESULT_DIR, "ml_model_results.csv"), index=False)
    print(f"\n{'='*60}")
    print("ML MODEL PERFORMANCE SUMMARY")
    print(f"{'='*60}")
    print(results_df.to_string(index=False))


def run_ml_training(X_train, X_test, y_train, y_test):
    """Run complete ML pipeline."""
    results_df, models = train_and_evaluate(X_train, X_test, y_train, y_test)
    plot_model_comparison(results_df)
    plot_confusion_matrices(models, X_test, y_test)
    plot_roc_curves(models, X_test, y_test)

    # Cross-validation
    cv_df = cross_validate_models(models, X_train, y_train, n_folds=10)

    # SHAP
    run_shap_analysis(models, X_train, X_test, list(X_train.columns))

    # IEEE export
    export_ieee_results(results_df, cv_df)
    save_results(results_df)

    return results_df, models
