"""
IPL Cricket Match Win Prediction - Enhanced Feature Engineering
================================================================
Step 3: Create rich features from matches + deliveries data
Enhanced: ELO ratings, rolling stats, momentum, interaction features
"""
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler


def compute_team_stats(matches, deliveries):
    """Compute team-level statistics from deliveries data."""
    print("[FE] Computing team batting/bowling statistics...")

    # Team total runs per match (innings-wise)
    innings_runs = deliveries.groupby(['match_id', 'inning', 'batting_team']).agg(
        total_runs=('total_runs', 'sum'),
        balls_faced=('ball', 'count'),
        wickets_fallen=('player_dismissed', lambda x: x.notna().sum() if hasattr(x, 'notna') else (x != 'Unknown').sum()),
        fours=('batsman_runs', lambda x: (x == 4).sum()),
        sixes=('batsman_runs', lambda x: (x == 6).sum()),
        extras=('extra_runs', 'sum'),
        dots=('total_runs', lambda x: (x == 0).sum()),
    ).reset_index()

    # Compute run rate
    innings_runs['run_rate'] = (innings_runs['total_runs'] / innings_runs['balls_faced']) * 6
    innings_runs['boundary_pct'] = (innings_runs['fours'] + innings_runs['sixes']) / innings_runs['balls_faced'] * 100
    innings_runs['dot_pct'] = innings_runs['dots'] / innings_runs['balls_faced'] * 100

    # Team average stats
    team_batting_avg = innings_runs.groupby('batting_team').agg(
        avg_score=('total_runs', 'mean'),
        avg_run_rate=('run_rate', 'mean'),
        avg_boundary_pct=('boundary_pct', 'mean'),
        avg_wickets_lost=('wickets_fallen', 'mean'),
        avg_dot_pct=('dot_pct', 'mean'),
        total_matches_batted=('match_id', 'nunique'),
    ).reset_index()

    return team_batting_avg


def compute_h2h_stats(matches):
    """Head-to-head statistics between teams."""
    print("[FE] Computing head-to-head statistics...")
    h2h_records = {}
    teams = matches['team1'].unique()

    for t1 in teams:
        for t2 in teams:
            if t1 != t2:
                mask = ((matches['team1'] == t1) & (matches['team2'] == t2)) | \
                       ((matches['team1'] == t2) & (matches['team2'] == t1))
                h2h_matches = matches[mask]
                total = len(h2h_matches)
                if total > 0:
                    wins = (h2h_matches['winner'] == t1).sum()
                    h2h_records[(t1, t2)] = wins / total
                else:
                    h2h_records[(t1, t2)] = 0.5
    return h2h_records


def compute_venue_stats(matches):
    """Team performance at each venue."""
    print("[FE] Computing venue-specific performance...")
    venue_stats = {}
    teams = matches['team1'].unique()
    venues = matches['venue'].unique()

    for team in teams:
        for venue in venues:
            mask = ((matches['team1'] == team) | (matches['team2'] == team)) & (matches['venue'] == venue)
            venue_matches = matches[mask]
            total = len(venue_matches)
            if total >= 2:
                wins = (venue_matches['winner'] == team).sum()
                venue_stats[(team, venue)] = wins / total
            else:
                venue_stats[(team, venue)] = 0.5
    return venue_stats


def compute_recent_form(matches, window=5):
    """Compute recent form (win % in last N matches) for each team at each match."""
    print(f"[FE] Computing recent form (last {window} matches)...")
    matches_sorted = matches.sort_values('id' if 'id' in matches.columns else 'date').reset_index(drop=True)

    team1_form = []
    team2_form = []

    for idx, row in matches_sorted.iterrows():
        t1, t2 = row['team1'], row['team2']

        # Past matches for team1
        past1 = matches_sorted.iloc[:idx]
        past1 = past1[(past1['team1'] == t1) | (past1['team2'] == t1)].tail(window)
        if len(past1) > 0:
            form1 = (past1['winner'] == t1).mean()
        else:
            form1 = 0.5

        # Past matches for team2
        past2 = matches_sorted.iloc[:idx]
        past2 = past2[(past2['team1'] == t2) | (past2['team2'] == t2)].tail(window)
        if len(past2) > 0:
            form2 = (past2['winner'] == t2).mean()
        else:
            form2 = 0.5

        team1_form.append(form1)
        team2_form.append(form2)

    matches_sorted['team1_recent_form'] = team1_form
    matches_sorted['team2_recent_form'] = team2_form
    return matches_sorted


def compute_elo_ratings(matches, K=32, initial_elo=1500):
    """Compute ELO ratings for each team that evolve match-by-match."""
    print("[FE] Computing ELO ratings...")
    matches_sorted = matches.sort_values('id' if 'id' in matches.columns else 'date').reset_index(drop=True)

    elo = {}
    team1_elos = []
    team2_elos = []
    elo_diffs = []

    for _, row in matches_sorted.iterrows():
        t1, t2, winner = row['team1'], row['team2'], row['winner']

        # Initialize if new team
        if t1 not in elo:
            elo[t1] = initial_elo
        if t2 not in elo:
            elo[t2] = initial_elo

        r1, r2 = elo[t1], elo[t2]
        team1_elos.append(r1)
        team2_elos.append(r2)
        elo_diffs.append(r1 - r2)

        # Expected scores
        e1 = 1.0 / (1.0 + 10.0 ** ((r2 - r1) / 400.0))
        e2 = 1.0 - e1

        # Actual scores
        if winner == t1:
            s1, s2 = 1.0, 0.0
        elif winner == t2:
            s1, s2 = 0.0, 1.0
        else:
            s1, s2 = 0.5, 0.5

        # Update ratings
        elo[t1] = r1 + K * (s1 - e1)
        elo[t2] = r2 + K * (s2 - e2)

    matches_sorted['team1_elo'] = team1_elos
    matches_sorted['team2_elo'] = team2_elos
    matches_sorted['elo_diff'] = elo_diffs

    return matches_sorted


def compute_win_streaks(matches):
    """Compute current win/loss streak for each team at each match point."""
    print("[FE] Computing win streaks / momentum...")
    matches_sorted = matches.sort_values('id' if 'id' in matches.columns else 'date').reset_index(drop=True)

    team_streaks = {}  # team -> current streak (positive=winning, negative=losing)
    t1_streaks = []
    t2_streaks = []

    for _, row in matches_sorted.iterrows():
        t1, t2, winner = row['team1'], row['team2'], row['winner']

        # Record current streaks BEFORE updating
        t1_streaks.append(team_streaks.get(t1, 0))
        t2_streaks.append(team_streaks.get(t2, 0))

        # Update streaks
        if winner == t1:
            team_streaks[t1] = max(0, team_streaks.get(t1, 0)) + 1
            team_streaks[t2] = min(0, team_streaks.get(t2, 0)) - 1
        elif winner == t2:
            team_streaks[t1] = min(0, team_streaks.get(t1, 0)) - 1
            team_streaks[t2] = max(0, team_streaks.get(t2, 0)) + 1

    matches_sorted['team1_streak'] = t1_streaks
    matches_sorted['team2_streak'] = t2_streaks
    matches_sorted['streak_diff'] = np.array(t1_streaks) - np.array(t2_streaks)

    return matches_sorted


def compute_rolling_batting_stats(matches, deliveries, window=10):
    """Compute rolling batting stats using last N match performances."""
    print(f"[FE] Computing rolling batting stats (window={window})...")
    matches_sorted = matches.sort_values('id' if 'id' in matches.columns else 'date').reset_index(drop=True)

    # Build match-level batting stats
    innings = deliveries.groupby(['match_id', 'batting_team']).agg(
        total_runs=('total_runs', 'sum'),
        balls=('ball', 'count'),
    ).reset_index()
    innings['rr'] = (innings['total_runs'] / innings['balls']) * 6

    # For each match, get rolling avg runs and rr for team1 and team2
    t1_rolling_runs = []
    t1_rolling_rr = []
    t2_rolling_runs = []
    t2_rolling_rr = []

    match_id_col = 'id' if 'id' in matches_sorted.columns else 'match_id'

    for _, row in matches_sorted.iterrows():
        mid = row[match_id_col]
        t1, t2 = row['team1'], row['team2']

        # Get past innings for team1
        past_t1 = innings[(innings['batting_team'] == t1) & (innings['match_id'] < mid)].tail(window)
        if len(past_t1) >= 2:
            t1_rolling_runs.append(past_t1['total_runs'].mean())
            t1_rolling_rr.append(past_t1['rr'].mean())
        else:
            t1_rolling_runs.append(np.nan)
            t1_rolling_rr.append(np.nan)

        # Get past innings for team2
        past_t2 = innings[(innings['batting_team'] == t2) & (innings['match_id'] < mid)].tail(window)
        if len(past_t2) >= 2:
            t2_rolling_runs.append(past_t2['total_runs'].mean())
            t2_rolling_rr.append(past_t2['rr'].mean())
        else:
            t2_rolling_runs.append(np.nan)
            t2_rolling_rr.append(np.nan)

    matches_sorted['team1_rolling_runs'] = t1_rolling_runs
    matches_sorted['team1_rolling_rr'] = t1_rolling_rr
    matches_sorted['team2_rolling_runs'] = t2_rolling_runs
    matches_sorted['team2_rolling_rr'] = t2_rolling_rr
    matches_sorted['rolling_runs_diff'] = (
        matches_sorted['team1_rolling_runs'].fillna(0) - matches_sorted['team2_rolling_runs'].fillna(0)
    )
    matches_sorted['rolling_rr_diff'] = (
        matches_sorted['team1_rolling_rr'].fillna(0) - matches_sorted['team2_rolling_rr'].fillna(0)
    )

    return matches_sorted


def engineer_features(matches, deliveries):
    """Full feature engineering pipeline (enhanced)."""
    print(f"\n{'='*60}")
    print("ENHANCED FEATURE ENGINEERING")
    print(f"{'='*60}")

    # Sort matches
    matches = matches.sort_values('id' if 'id' in matches.columns else 'date').reset_index(drop=True)

    # 1. Basic toss features
    print("[FE] Creating toss features...")
    matches['toss_winner_is_team1'] = (matches['toss_winner'] == matches['team1']).astype(int)
    matches['chose_bat'] = (matches['toss_decision'] == 'bat').astype(int)
    matches['chose_field'] = (matches['toss_decision'] == 'field').astype(int)

    # 2. Team batting stats from deliveries
    team_stats = compute_team_stats(matches, deliveries)

    # Merge team1 stats
    matches = matches.merge(
        team_stats.rename(columns={
            'batting_team': 'team1',
            'avg_score': 'team1_avg_score',
            'avg_run_rate': 'team1_avg_rr',
            'avg_boundary_pct': 'team1_boundary_pct',
            'avg_wickets_lost': 'team1_avg_wickets_lost',
            'avg_dot_pct': 'team1_dot_pct',
            'total_matches_batted': 'team1_matches'
        }), on='team1', how='left'
    )

    # Merge team2 stats
    matches = matches.merge(
        team_stats.rename(columns={
            'batting_team': 'team2',
            'avg_score': 'team2_avg_score',
            'avg_run_rate': 'team2_avg_rr',
            'avg_boundary_pct': 'team2_boundary_pct',
            'avg_wickets_lost': 'team2_avg_wickets_lost',
            'avg_dot_pct': 'team2_dot_pct',
            'total_matches_batted': 'team2_matches'
        }), on='team2', how='left'
    )

    # 3. Head-to-head stats
    h2h = compute_h2h_stats(matches)
    matches['team1_h2h_win_pct'] = matches.apply(
        lambda r: h2h.get((r['team1'], r['team2']), 0.5), axis=1)

    # 4. Venue stats
    venue_stats = compute_venue_stats(matches)
    matches['team1_venue_win_pct'] = matches.apply(
        lambda r: venue_stats.get((r['team1'], r['venue']), 0.5), axis=1)
    matches['team2_venue_win_pct'] = matches.apply(
        lambda r: venue_stats.get((r['team2'], r['venue']), 0.5), axis=1)

    # 5. Recent form
    matches = compute_recent_form(matches, window=5)

    # 6. ELO ratings (NEW)
    matches = compute_elo_ratings(matches, K=32)

    # 7. Win streaks / momentum (NEW)
    matches = compute_win_streaks(matches)

    # 8. Rolling batting stats (NEW)
    matches = compute_rolling_batting_stats(matches, deliveries, window=10)

    # 9. Score differential features
    matches['score_diff'] = matches['team1_avg_score'].fillna(0) - matches['team2_avg_score'].fillna(0)
    matches['rr_diff'] = matches['team1_avg_rr'].fillna(0) - matches['team2_avg_rr'].fillna(0)
    matches['form_diff'] = matches['team1_recent_form'] - matches['team2_recent_form']

    # 10. Interaction features (NEW)
    matches['toss_bat_interaction'] = matches['toss_winner_is_team1'] * matches['chose_bat']
    matches['elo_form_interaction'] = matches['elo_diff'] * matches['form_diff']
    matches['venue_h2h_interaction'] = matches['team1_venue_win_pct'] * matches['team1_h2h_win_pct']
    matches['boundary_diff'] = matches['team1_boundary_pct'].fillna(0) - matches['team2_boundary_pct'].fillna(0)
    matches['wickets_diff'] = matches['team1_avg_wickets_lost'].fillna(0) - matches['team2_avg_wickets_lost'].fillna(0)

    # 11. Season feature (NEW)
    if 'season' in matches.columns:
        matches['season_num'] = matches['season'].astype(int)

    # 12. Target variable: 1 if team1 wins, 0 if team2 wins
    matches['target'] = (matches['winner'] == matches['team1']).astype(int)

    # Fill NaN in numeric columns
    for col in matches.select_dtypes(include='number').columns:
        matches[col] = matches[col].fillna(matches[col].median())

    print(f"\n[FE] Engineered dataset shape: {matches.shape}")
    print(f"[FE] Features created: {len(matches.columns)} columns")

    return matches


def prepare_ml_data(matches):
    """Prepare final X, y for ML models."""
    print(f"\n{'='*60}")
    print("DATA SPLITTING & FEATURE SCALING")
    print(f"{'='*60}")

    feature_cols = [
        # Toss features
        'toss_winner_is_team1', 'chose_bat', 'chose_field',
        # Team batting stats
        'team1_avg_score', 'team2_avg_score',
        'team1_avg_rr', 'team2_avg_rr',
        'team1_boundary_pct', 'team2_boundary_pct',
        'team1_avg_wickets_lost', 'team2_avg_wickets_lost',
        'team1_dot_pct', 'team2_dot_pct',
        # H2H and venue
        'team1_h2h_win_pct',
        'team1_venue_win_pct', 'team2_venue_win_pct',
        # Form
        'team1_recent_form', 'team2_recent_form',
        # Differentials
        'score_diff', 'rr_diff', 'form_diff',
        # NEW: ELO
        'team1_elo', 'team2_elo', 'elo_diff',
        # NEW: Streaks
        'team1_streak', 'team2_streak', 'streak_diff',
        # NEW: Rolling stats
        'team1_rolling_runs', 'team1_rolling_rr',
        'team2_rolling_runs', 'team2_rolling_rr',
        'rolling_runs_diff', 'rolling_rr_diff',
        # NEW: Interactions
        'toss_bat_interaction', 'elo_form_interaction',
        'venue_h2h_interaction', 'boundary_diff', 'wickets_diff',
    ]

    # Also encode team1, team2, venue
    le_team = LabelEncoder()
    le_venue = LabelEncoder()

    all_teams = pd.concat([matches['team1'], matches['team2']]).unique()
    le_team.fit(all_teams)
    le_venue.fit(matches['venue'])

    matches['team1_encoded'] = le_team.transform(matches['team1'])
    matches['team2_encoded'] = le_team.transform(matches['team2'])
    matches['venue_encoded'] = le_venue.transform(matches['venue'])

    feature_cols += ['team1_encoded', 'team2_encoded', 'venue_encoded']

    # Add season if available
    if 'season_num' in matches.columns:
        feature_cols.append('season_num')

    # Filter to available columns
    available_cols = [c for c in feature_cols if c in matches.columns]
    print(f"[ML] Using {len(available_cols)} features: {available_cols}")

    X = matches[available_cols].copy()
    y = matches['target'].copy()

    # Scale features
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)

    # Train/test split (80/20, chronological)
    from sklearn.model_selection import train_test_split
    split_idx = int(len(X_scaled) * 0.8)
    X_train, X_test = X_scaled.iloc[:split_idx], X_scaled.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"[ML] Training set: {X_train.shape}, Test set: {X_test.shape}")
    print(f"[ML] Train target distribution:\n{y_train.value_counts()}")
    print(f"[ML] Test target distribution:\n{y_test.value_counts()}")

    return X_train, X_test, y_train, y_test, scaler, le_team, le_venue, available_cols


def save_feature_data(matches, output_dir="outputs/data"):
    """Save engineered features."""
    os.makedirs(output_dir, exist_ok=True)
    matches.to_csv(os.path.join(output_dir, "features_engineered.csv"), index=False)
    print(f"[FE] Engineered features saved to {output_dir}/features_engineered.csv")


if __name__ == "__main__":
    from data_loader import load_data, clean_data
    matches, deliveries = load_data()
    matches, deliveries = clean_data(matches, deliveries)
    matches = engineer_features(matches, deliveries)
    save_feature_data(matches)
    X_train, X_test, y_train, y_test, scaler, le_team, le_venue, feature_cols = prepare_ml_data(matches)
