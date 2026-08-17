"""
IPL Cricket Match Win Prediction - Exploratory Data Analysis
=============================================================
Step 2: EDA with comprehensive visualizations
"""
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

PLOT_DIR = "outputs/plots"
os.makedirs(PLOT_DIR, exist_ok=True)

plt.rcParams.update({
    'figure.figsize': (12, 6),
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'figure.dpi': 100,
    'savefig.bbox': 'tight',
    'savefig.dpi': 150,
})

COLORS = sns.color_palette("husl", 15)


def plot_team_wins(matches):
    """Team-wise total wins distribution."""
    fig, ax = plt.subplots(figsize=(14, 7))
    win_counts = matches['winner'].value_counts()
    bars = ax.barh(win_counts.index, win_counts.values, color=COLORS[:len(win_counts)])
    ax.set_xlabel('Number of Wins')
    ax.set_title('Total Wins by Each IPL Team')
    for bar, val in zip(bars, win_counts.values):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2, str(val),
                va='center', fontweight='bold', fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "01_team_wins_distribution.png"))
    plt.close()
    print("[EDA] Saved: 01_team_wins_distribution.png")


def plot_season_matches(matches):
    """Season-wise match count."""
    fig, ax = plt.subplots(figsize=(14, 6))
    season_counts = matches['season'].value_counts().sort_index()
    ax.bar(season_counts.index.astype(str), season_counts.values, color='#3498db', edgecolor='white')
    ax.set_xlabel('Season')
    ax.set_ylabel('Number of Matches')
    ax.set_title('Matches per IPL Season')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "02_season_matches.png"))
    plt.close()
    print("[EDA] Saved: 02_season_matches.png")


def plot_toss_analysis(matches):
    """Toss decision and its impact on winning."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Toss decision distribution
    toss_dec = matches['toss_decision'].value_counts()
    axes[0].pie(toss_dec.values, labels=toss_dec.index, autopct='%1.1f%%',
                colors=['#e74c3c', '#2ecc71'], startangle=90, textprops={'fontsize': 12})
    axes[0].set_title('Toss Decision Distribution')

    # Toss winner = Match winner?
    matches_copy = matches.copy()
    matches_copy['toss_win_match_win'] = (matches_copy['toss_winner'] == matches_copy['winner'])
    toss_match = matches_copy['toss_win_match_win'].value_counts()
    axes[1].bar(['Toss Winner\nWon Match', 'Toss Winner\nLost Match'],
                toss_match.values, color=['#2ecc71', '#e74c3c'])
    axes[1].set_title('Does Toss Winner Win the Match?')
    axes[1].set_ylabel('Count')

    # Toss decision win %
    toss_bat = matches_copy[matches_copy['toss_decision'] == 'bat']
    toss_field = matches_copy[matches_copy['toss_decision'] == 'field']
    bat_win = (toss_bat['toss_winner'] == toss_bat['winner']).mean() * 100
    field_win = (toss_field['toss_winner'] == toss_field['winner']).mean() * 100
    axes[2].bar(['Chose Bat', 'Chose Field'], [bat_win, field_win],
                color=['#f39c12', '#9b59b6'])
    axes[2].set_title('Win % After Toss Decision')
    axes[2].set_ylabel('Win Percentage (%)')
    axes[2].set_ylim(0, 100)
    for i, v in enumerate([bat_win, field_win]):
        axes[2].text(i, v + 1, f'{v:.1f}%', ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "03_toss_analysis.png"))
    plt.close()
    print("[EDA] Saved: 03_toss_analysis.png")


def plot_venue_performance(matches):
    """Top venue performance."""
    fig, ax = plt.subplots(figsize=(14, 8))
    venue_counts = matches['venue'].value_counts().head(15)
    ax.barh(venue_counts.index, venue_counts.values, color=sns.color_palette("viridis", 15))
    ax.set_xlabel('Number of Matches')
    ax.set_title('Top 15 Venues by Number of Matches')
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "04_venue_performance.png"))
    plt.close()
    print("[EDA] Saved: 04_venue_performance.png")


def plot_win_margins(matches):
    """Distribution of win margins (runs and wickets)."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Win by runs
    col_runs = 'win_by_runs' if 'win_by_runs' in matches.columns else 'result_margin'
    col_wickets = 'win_by_wickets' if 'win_by_wickets' in matches.columns else None

    runs_wins = matches[matches[col_runs] > 0][col_runs]
    axes[0].hist(runs_wins, bins=20, color='#e74c3c', edgecolor='white', alpha=0.8)
    axes[0].set_xlabel('Win Margin (Runs)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Distribution of Win by Runs')
    axes[0].axvline(runs_wins.mean(), color='black', linestyle='--', label=f'Mean: {runs_wins.mean():.1f}')
    axes[0].legend()

    if col_wickets:
        wicket_wins = matches[matches[col_wickets] > 0][col_wickets]
        axes[1].hist(wicket_wins, bins=10, color='#2ecc71', edgecolor='white', alpha=0.8)
        axes[1].set_xlabel('Win Margin (Wickets)')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Distribution of Win by Wickets')
        axes[1].axvline(wicket_wins.mean(), color='black', linestyle='--',
                        label=f'Mean: {wicket_wins.mean():.1f}')
        axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "05_win_margins.png"))
    plt.close()
    print("[EDA] Saved: 05_win_margins.png")


def plot_top_players(matches):
    """Top player of match winners."""
    fig, ax = plt.subplots(figsize=(14, 7))
    if 'player_of_match' in matches.columns:
        pom = matches['player_of_match'].value_counts().head(15)
        bars = ax.barh(pom.index, pom.values, color=sns.color_palette("rocket", 15))
        ax.set_xlabel('Number of Awards')
        ax.set_title('Top 15 Player of the Match Winners')
        ax.invert_yaxis()
        for bar, val in zip(bars, pom.values):
            ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2,
                    str(val), va='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "06_top_players.png"))
    plt.close()
    print("[EDA] Saved: 06_top_players.png")


def plot_correlation_heatmap(matches):
    """Correlation matrix of numeric features."""
    fig, ax = plt.subplots(figsize=(10, 8))
    numeric_cols = matches.select_dtypes(include='number')
    corr = numeric_cols.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlBu_r',
                center=0, square=True, ax=ax, linewidths=0.5)
    ax.set_title('Correlation Matrix of Numeric Features')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "07_correlation_heatmap.png"))
    plt.close()
    print("[EDA] Saved: 07_correlation_heatmap.png")


def plot_season_trends(matches):
    """Season-wise trends in scores."""
    fig, ax = plt.subplots(figsize=(14, 6))
    col_runs = 'win_by_runs' if 'win_by_runs' in matches.columns else 'result_margin'
    season_runs = matches.groupby('season')[col_runs].mean()
    ax.plot(season_runs.index.astype(str), season_runs.values, marker='o', linewidth=2,
            color='#e74c3c', markersize=8)
    ax.fill_between(range(len(season_runs)), season_runs.values, alpha=0.2, color='#e74c3c')
    ax.set_xlabel('Season')
    ax.set_ylabel('Average Win Margin (Runs)')
    ax.set_title('Average Win Margin by Runs Across Seasons')
    plt.xticks(range(len(season_runs)), season_runs.index.astype(str), rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "08_season_trends.png"))
    plt.close()
    print("[EDA] Saved: 08_season_trends.png")


def run_eda(matches, deliveries):
    """Run complete EDA pipeline."""
    print(f"\n{'='*60}")
    print("EXPLORATORY DATA ANALYSIS (EDA)")
    print(f"{'='*60}")

    plot_team_wins(matches)
    plot_season_matches(matches)
    plot_toss_analysis(matches)
    plot_venue_performance(matches)
    plot_win_margins(matches)
    plot_top_players(matches)
    plot_correlation_heatmap(matches)
    plot_season_trends(matches)

    print(f"\n[EDA] All plots saved to {PLOT_DIR}/")
    return True


if __name__ == "__main__":
    from data_loader import load_data, clean_data
    matches, deliveries = load_data()
    matches, deliveries = clean_data(matches, deliveries)
    run_eda(matches, deliveries)
