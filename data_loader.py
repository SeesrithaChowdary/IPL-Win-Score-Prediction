"""
IPL Cricket Match Win Prediction - Data Loader
================================================
Step 1: Dataset loading, data cleaning, and imputation
"""
import os
import pandas as pd
import numpy as np

try:
    import kagglehub
    _KAGGLEHUB_AVAILABLE = True
except ImportError:
    _KAGGLEHUB_AVAILABLE = False


def download_dataset(data_dir="data"):
    """Download IPL dataset from Kaggle if not present."""
    matches_path = os.path.join(data_dir, "matches.csv")
    deliveries_path = os.path.join(data_dir, "deliveries.csv")

    if os.path.exists(matches_path) and os.path.exists(deliveries_path):
        print("[INFO] Dataset already exists locally.")
        return matches_path, deliveries_path

    print("[INFO] Downloading IPL dataset from Kaggle...")
    os.makedirs(data_dir, exist_ok=True)

    try:
        if not _KAGGLEHUB_AVAILABLE:
            raise ImportError("kagglehub not installed")
        path = kagglehub.dataset_download("manasgarg/ipl")
        print(f"[INFO] Downloaded to: {path}")
        # Copy files to our data directory
        import shutil
        for f in os.listdir(path):
            src = os.path.join(path, f)
            dst = os.path.join(data_dir, f)
            if os.path.isfile(src):
                shutil.copy2(src, dst)
                print(f"  Copied: {f}")
    except Exception as e:
        print(f"[WARN] Kaggle download failed: {e}")
        print("[INFO] Trying alternative download via URL...")
        try:
            matches_url = "https://raw.githubusercontent.com/dsrscientist/dataset1/master/matches.csv"
            deliveries_url = "https://raw.githubusercontent.com/dsrscientist/dataset1/master/deliveries.csv"
            pd.read_csv(matches_url).to_csv(matches_path, index=False)
            pd.read_csv(deliveries_url).to_csv(deliveries_path, index=False)
            print("[INFO] Downloaded from alternative source.")
        except Exception as e2:
            print(f"[ERROR] Could not download dataset: {e2}")
            raise

    return matches_path, deliveries_path


def load_data(data_dir="data"):
    """Load matches and deliveries data."""
    matches_path = os.path.join(data_dir, "matches.csv")
    deliveries_path = os.path.join(data_dir, "deliveries.csv")

    if not os.path.exists(matches_path):
        download_dataset(data_dir)

    matches = pd.read_csv(matches_path)
    deliveries = pd.read_csv(deliveries_path)

    print(f"\n{'='*60}")
    print("DATASET OVERVIEW")
    print(f"{'='*60}")
    print(f"Matches shape: {matches.shape}")
    print(f"Deliveries shape: {deliveries.shape}")
    print(f"\nMatches columns: {list(matches.columns)}")
    print(f"\nDeliveries columns: {list(deliveries.columns)}")

    return matches, deliveries


def clean_data(matches, deliveries):
    """Data cleaning and imputation."""
    print(f"\n{'='*60}")
    print("DATA CLEANING & IMPUTATION")
    print(f"{'='*60}")

    # --- Matches Cleaning ---
    print(f"\nBefore cleaning - Matches: {matches.shape}")
    print(f"Missing values in matches:\n{matches.isnull().sum()}")

    # Drop matches with no result/winner
    matches = matches.dropna(subset=['winner']).copy()

    # Handle DL applied column - rename if needed
    if 'dl_applied' in matches.columns:
        matches.rename(columns={'dl_applied': 'dls_applied'}, inplace=True)
    if 'method' in matches.columns:
        matches['dls_applied'] = matches['method'].notna().astype(int)

    # Fill missing city with venue-based imputation
    if 'city' in matches.columns:
        venue_city = matches.dropna(subset=['city']).groupby('venue')['city'].first()
        matches['city'] = matches.apply(
            lambda row: venue_city.get(row['venue'], 'Unknown') if pd.isna(row['city']) else row['city'],
            axis=1
        )

    # Fill remaining missing values
    for col in matches.select_dtypes(include='object').columns:
        matches[col] = matches[col].fillna('Unknown')

    for col in matches.select_dtypes(include='number').columns:
        matches[col] = matches[col].fillna(0)

    print(f"After cleaning - Matches: {matches.shape}")
    print(f"Remaining nulls: {matches.isnull().sum().sum()}")

    # --- Deliveries Cleaning ---
    print(f"\nBefore cleaning - Deliveries: {deliveries.shape}")
    deliveries = deliveries.copy()

    for col in deliveries.select_dtypes(include='object').columns:
        deliveries[col] = deliveries[col].fillna('Unknown')
    for col in deliveries.select_dtypes(include='number').columns:
        deliveries[col] = deliveries[col].fillna(0)

    print(f"After cleaning - Deliveries: {deliveries.shape}")
    print(f"Remaining nulls: {deliveries.isnull().sum().sum()}")

    # --- Data Overview ---
    print(f"\n{'='*60}")
    print("CLEANED DATA SUMMARY")
    print(f"{'='*60}")
    print(f"\nMatches - Seasons: {sorted(matches['season'].unique())}")
    print(f"Matches - Teams: {sorted(matches['team1'].unique())}")
    print(f"Matches - Total matches: {len(matches)}")
    print(f"\nMatches dtypes:\n{matches.dtypes}")
    print(f"\nMatches describe:\n{matches.describe()}")

    return matches, deliveries


def save_cleaned_data(matches, deliveries, output_dir="outputs/data"):
    """Save cleaned data to CSV."""
    os.makedirs(output_dir, exist_ok=True)
    matches.to_csv(os.path.join(output_dir, "matches_cleaned.csv"), index=False)
    deliveries.to_csv(os.path.join(output_dir, "deliveries_cleaned.csv"), index=False)
    print(f"\n[INFO] Cleaned data saved to {output_dir}/")


if __name__ == "__main__":
    matches, deliveries = load_data()
    matches, deliveries = clean_data(matches, deliveries)
    save_cleaned_data(matches, deliveries)
