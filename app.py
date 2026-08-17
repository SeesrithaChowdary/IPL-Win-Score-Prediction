"""

IPL Cricket Match Win Prediction - Flask Web App (Enterprise)
=============================================================
Full dashboard: predictions, EDA gallery, model comparison, plots viewer,
download/export capabilities, dark/light theme
"""
import os
import sys
import json
import glob
import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, request, jsonify, send_from_directory

app = Flask(__name__)

MODEL_DIR = "outputs/models"
PLOT_DIR = "outputs/plots"
RESULT_DIR = "outputs/results"


def load_artifacts():
    """Load trained model and preprocessing artifacts."""
    artifacts = {}
    try:
        model_candidates = [
            "Voting_Ensemble.pkl", "Stacking_Ensemble.pkl",
            "XGBoost_Tuned.pkl", "LightGBM_Tuned.pkl",
            "Random_Forest.pkl", "XGBoost.pkl", "Gradient_Boosting.pkl",
            "CatBoost.pkl", "Logistic_Regression.pkl"
        ]
        for mc in model_candidates:
            path = os.path.join(MODEL_DIR, mc)
            if os.path.exists(path):
                artifacts['model'] = joblib.load(path)
                artifacts['model_name'] = mc.replace('.pkl', '').replace('_', ' ')
                break

        artifacts['scaler'] = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
        artifacts['le_team'] = joblib.load(os.path.join(MODEL_DIR, "le_team.pkl"))
        artifacts['le_venue'] = joblib.load(os.path.join(MODEL_DIR, "le_venue.pkl"))
        artifacts['feature_cols'] = joblib.load(os.path.join(MODEL_DIR, "feature_cols.pkl"))

        results_path = os.path.join(RESULT_DIR, "overall_results.csv")
        if os.path.exists(results_path):
            artifacts['results'] = pd.read_csv(results_path).to_dict('records')

        cv_path = os.path.join(RESULT_DIR, "cross_validation_results.csv")
        if os.path.exists(cv_path):
            artifacts['cv_results'] = pd.read_csv(cv_path).to_dict('records')

        fe_path = "outputs/data/features_engineered.csv"
        if os.path.exists(fe_path):
            artifacts['features_df'] = pd.read_csv(fe_path)

        # Get all plot files
        artifacts['plots'] = sorted(glob.glob(os.path.join(PLOT_DIR, "*.png")))

        print(f"[APP] Loaded model: {artifacts.get('model_name', 'None')}")
        print(f"[APP] Available plots: {len(artifacts.get('plots', []))}")
        return artifacts
    except Exception as e:
        print(f"[APP] Error loading artifacts: {e}")
        return artifacts


artifacts = load_artifacts()


def get_teams_and_venues():
    if 'le_team' in artifacts:
        teams = sorted(artifacts['le_team'].classes_.tolist())
    else:
        teams = ["Chennai Super Kings", "Mumbai Indians", "Royal Challengers Bangalore",
                 "Kolkata Knight Riders", "Delhi Capitals", "Rajasthan Royals",
                 "Sunrisers Hyderabad", "Punjab Kings"]
    if 'le_venue' in artifacts:
        venues = sorted(artifacts['le_venue'].classes_.tolist())
    else:
        venues = ["Wankhede Stadium"]
    return teams, venues


@app.route('/')
def index():
    teams, venues = get_teams_and_venues()
    results = artifacts.get('results', [])
    cv_results = artifacts.get('cv_results', [])

    # Get plot filenames
    plot_files = [os.path.basename(p) for p in artifacts.get('plots', [])]

    # Categorize plots
    eda_plots = [p for p in plot_files if any(p.startswith(f"{i:02d}_") for i in range(1, 9))]
    ml_plots = [p for p in plot_files if any(p.startswith(f"{i:02d}_") for i in range(9, 12)) or p.startswith("19_") or p.startswith("20_")]
    dl_plots = [p for p in plot_files if any(p.startswith(f"{i:02d}_") for i in range(12, 15)) or p.startswith("18_")]
    explain_plots = [p for p in plot_files if any(p.startswith(f"{i:02d}_") for i in range(15, 23))]

    return render_template('index.html', teams=teams, venues=venues,
                           results=results, cv_results=cv_results,
                           eda_plots=eda_plots, ml_plots=ml_plots,
                           dl_plots=dl_plots, explain_plots=explain_plots,
                           total_models=len(results))


@app.route('/plots/<path:filename>')
def serve_plot(filename):
    return send_from_directory(os.path.abspath(PLOT_DIR), filename)


@app.route('/api/export-results')
def export_results():
    """Export overall results as CSV download."""
    results_path = os.path.join(RESULT_DIR, "overall_results.csv")
    if os.path.exists(results_path):
        return send_from_directory(
            os.path.abspath(RESULT_DIR), "overall_results.csv",
            as_attachment=True, download_name="ipl_model_results.csv"
        )
    return jsonify({'error': 'No results available'}), 404


@app.route('/api/download-plot/<path:filename>')
def download_plot(filename):
    """Download a specific plot as attachment."""
    return send_from_directory(
        os.path.abspath(PLOT_DIR), filename,
        as_attachment=True
    )


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        team1 = data['team1']
        team2 = data['team2']
        venue = data['venue']
        toss_winner = data['toss_winner']
        toss_decision = data['toss_decision']

        if 'model' not in artifacts:
            return jsonify({'error': 'Model not loaded. Run python main.py first.'}), 500

        model = artifacts['model']
        scaler = artifacts['scaler']
        le_team = artifacts['le_team']
        le_venue = artifacts['le_venue']
        feature_cols = artifacts['feature_cols']

        features = {}
        features['toss_winner_is_team1'] = 1 if toss_winner == team1 else 0
        features['chose_bat'] = 1 if toss_decision == 'bat' else 0
        features['chose_field'] = 1 if toss_decision == 'field' else 0

        if 'features_df' in artifacts:
            df = artifacts['features_df']
            for stat in ['avg_score', 'avg_rr', 'boundary_pct', 'avg_wickets_lost', 'dot_pct']:
                col1, col2 = f'team1_{stat}', f'team2_{stat}'
                if col1 in df.columns:
                    t1_val = df[df['team1'] == team1][col1].mean()
                    t2_val = df[df['team2'] == team2][col2].mean()
                    features[col1] = t1_val if not np.isnan(t1_val) else df[col1].median()
                    features[col2] = t2_val if not np.isnan(t2_val) else df[col2].median()

            if 'team1_h2h_win_pct' in df.columns:
                mask = ((df['team1'] == team1) & (df['team2'] == team2)) | \
                       ((df['team1'] == team2) & (df['team2'] == team1))
                h2h = df[mask]
                features['team1_h2h_win_pct'] = (h2h['winner'] == team1).mean() if len(h2h) > 0 and 'winner' in h2h.columns else 0.5

            for col in ['team1_venue_win_pct', 'team2_venue_win_pct']:
                features[col] = 0.5
            features['team1_recent_form'] = 0.5
            features['team2_recent_form'] = 0.5
            features['score_diff'] = features.get('team1_avg_score', 0) - features.get('team2_avg_score', 0)
            features['rr_diff'] = features.get('team1_avg_rr', 0) - features.get('team2_avg_rr', 0)
            features['form_diff'] = 0.0

        try:
            features['team1_encoded'] = le_team.transform([team1])[0]
        except:
            features['team1_encoded'] = 0
        try:
            features['team2_encoded'] = le_team.transform([team2])[0]
        except:
            features['team2_encoded'] = 0
        try:
            features['venue_encoded'] = le_venue.transform([venue])[0]
        except:
            features['venue_encoded'] = 0

        feature_vector = [features.get(col, 0) for col in feature_cols]
        feature_array = np.array(feature_vector).reshape(1, -1)
        feature_scaled = scaler.transform(feature_array)

        prediction = model.predict(feature_scaled)[0]
        if hasattr(model, 'predict_proba'):
            probs = model.predict_proba(feature_scaled)[0]
            team1_prob = float(probs[1])
            team2_prob = float(probs[0])
        else:
            team1_prob = float(prediction)
            team2_prob = 1.0 - team1_prob

        winner = team1 if prediction == 1 else team2

        return jsonify({
            'winner': winner, 'team1': team1, 'team2': team2,
            'team1_probability': round(team1_prob * 100, 1),
            'team2_probability': round(team2_prob * 100, 1),
            'model_used': artifacts.get('model_name', 'Unknown'),
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("\n[APP] IPL Cricket Match Win Prediction - Enhanced Web App")
    print("  Open: http://localhost:5000")
    print("  Press Ctrl+C to stop\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
