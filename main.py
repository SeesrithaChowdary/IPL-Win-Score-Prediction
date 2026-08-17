"""
IPL Cricket Match Win Prediction - Main Pipeline (Enhanced)
=============================================================
Orchestrator: Full ML/DL pipeline with LSTM, ensembles, tuning, SHAP
"""
import os
import sys
import io
import warnings
warnings.filterwarnings('ignore')

# Safe UTF-8 stdout wrapper — only apply when a real buffer is available
try:
    if hasattr(sys.stdout, 'buffer'):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
except Exception:
    pass

from data_loader import load_data, clean_data, download_dataset, save_cleaned_data
from eda import run_eda
from feature_engineering import engineer_features, prepare_ml_data, save_feature_data
from model_training import run_ml_training
from lstm_model import train_lstm
from explainability import run_explainability

import joblib
import pandas as pd


def main():
    print("=" * 70)
    print("  IPL CRICKET MATCH WIN PREDICTION - ENHANCED PIPELINE")
    print("  IEEE Conference Ready | 20+ Models | LSTM + FFN + Ensembles")
    print("=" * 70)

    # Step 1: Data
    print("\n>> STEP 1: DATA LOADING")
    download_dataset("data")
    matches, deliveries = load_data("data")
    matches, deliveries = clean_data(matches, deliveries)
    save_cleaned_data(matches, deliveries)

    # Step 2: EDA
    print("\n>> STEP 2: EXPLORATORY DATA ANALYSIS")
    run_eda(matches, deliveries)

    # Step 3: Feature Engineering
    print("\n>> STEP 3: FEATURE ENGINEERING")
    matches_fe = engineer_features(matches, deliveries)
    save_feature_data(matches_fe)

    # Step 4: ML Training (15 base + 3 tuned + 2 ensembles + CV + SHAP)
    print("\n>> STEP 4: ML MODEL TRAINING (15 Models + Tuning + Ensembles)")
    X_train, X_test, y_train, y_test, scaler, le_team, le_venue, feature_cols = prepare_ml_data(matches_fe)
    ml_results, models = run_ml_training(X_train, X_test, y_train, y_test)

    # Step 5: Deep Learning (FFN)
    print("\n>> STEP 5: DEEP LEARNING - FFN")
    try:
        from deep_learning import run_deep_learning
    except Exception as err:
        raise RuntimeError(
            "Failed to import the deep learning module. "
            "Please run with the project virtual environment using Python 3.12.x and install requirements.txt. "
            f"Original error: {err}"
        ) from err

    dl_model, dl_acc = run_deep_learning(X_train, X_test, y_train, y_test, ml_results)

    # Step 6: LSTM
    print("\n>> STEP 6: DEEP LEARNING - LSTM (Bidirectional + Attention)")
    lstm_model_obj, lstm_acc, lstm_history = train_lstm(X_train, X_test, y_train, y_test,
                                                        epochs=150, batch_size=32, lr=0.001)

    # Step 7: Explainability (LIME + Feature Importance)
    print("\n>> STEP 7: EXPLAINABILITY (LIME + FEATURE IMPORTANCE)")
    run_explainability(models, X_train, X_test, y_test, feature_cols)

    # Step 8: Save all artifacts
    print("\n>> STEP 8: SAVING ALL ARTIFACTS")
    joblib.dump(scaler, "outputs/models/scaler.pkl")
    joblib.dump(le_team, "outputs/models/le_team.pkl")
    joblib.dump(le_venue, "outputs/models/le_venue.pkl")
    joblib.dump(feature_cols, "outputs/models/feature_cols.pkl")

    # Overall results
    overall = ml_results.copy()
    dl_rows = pd.DataFrame([
        {'Model': 'FFN (Deep Learning)', 'Accuracy': round(dl_acc, 4),
         'Precision': '-', 'Recall': '-', 'F1-Score': '-', 'ROC-AUC': '-'},
        {'Model': 'LSTM (Bi-LSTM + Attention)', 'Accuracy': round(lstm_acc, 4),
         'Precision': '-', 'Recall': '-', 'F1-Score': '-', 'ROC-AUC': '-'},
    ])
    overall = pd.concat([overall, dl_rows], ignore_index=True)
    overall = overall.sort_values('Accuracy', ascending=False)
    overall.to_csv("outputs/results/overall_results.csv", index=False)

    # Final summary
    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE - FINAL RESULTS")
    print("=" * 70)
    print(overall.to_string(index=False))
    print(f"\nTotal models trained: {len(overall)}")
    print(f"Best ML model: {overall.iloc[0]['Model']} ({overall.iloc[0]['Accuracy']:.2%})")
    print(f"\n[OK] Plots: outputs/plots/")
    print("[OK] Models: outputs/models/")
    print("[OK] Results: outputs/results/")
    print("[OK] Run 'python app.py' for web app")
    print("=" * 70)


if __name__ == "__main__":
    main()
