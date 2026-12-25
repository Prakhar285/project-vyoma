from pathlib import Path
import numpy as np
import pandas as pd


def generate_dataset(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Split into 3 realistic weather regimes: calm (40%), flood-prone (30%), fire-prone (30%)
    n_calm = int(n_samples * 0.40)
    n_flood = int(n_samples * 0.30)
    n_fire = n_samples - n_calm - n_flood

    # 1. Calm / Normal days
    calm = pd.DataFrame({
        "rainfall":       rng.uniform(0, 25, n_calm),
        "wind":           rng.uniform(2, 30, n_calm),
        "temp":           rng.uniform(12, 33, n_calm),
        "humidity":       rng.uniform(35, 80, n_calm),
        "frp":            rng.uniform(0, 8, n_calm),          # Fire Radiative Power (MW)
        "spectral_delta": rng.uniform(0.0, 0.16, n_calm),
    })

    # 2. Flood / Heavy Storm scenarios
    flood = pd.DataFrame({
        "rainfall":       rng.uniform(30, 260, n_flood),
        "wind":           rng.uniform(15, 95, n_flood),
        "temp":           rng.uniform(14, 32, n_flood),
        "humidity":       rng.uniform(65, 100, n_flood),
        "frp":            rng.uniform(0, 5, n_flood),
        "spectral_delta": rng.uniform(0.10, 0.65, n_flood),   # ΔNDWI jump
    })

    # 3. Wildfire / Heatwave scenarios
    fire = pd.DataFrame({
        "rainfall":       rng.uniform(0, 12, n_fire),
        "wind":           rng.uniform(15, 85, n_fire),
        "temp":           rng.uniform(28, 49, n_fire),
        "humidity":       rng.uniform(5, 45, n_fire),
        "frp":            rng.uniform(10, 250, n_fire),       # Active satellite thermal spike
        "spectral_delta": rng.uniform(0.10, 0.70, n_fire),    # ΔNBR burn jump
    })

    df = pd.concat([calm, flood, fire], ignore_index=True)

    # Physically grounded flood & fire hazard scores (0 to ~100) + realistic sensor noise
    flood_score = (
        0.35 * np.clip(df["rainfall"] / 200.0, 0, 1) * 100
        + 0.40 * np.clip(df["spectral_delta"] / 0.50, 0, 1) * 100
        + 0.15 * np.clip(df["wind"] / 80.0, 0, 1) * 100
        + 0.10 * np.clip((df["humidity"] - 50) / 50.0, 0, 1) * 100
    )

    fire_score = (
        0.35 * np.clip(df["frp"] / 180.0, 0, 1) * 100
        + 0.25 * np.clip(df["spectral_delta"] / 0.55, 0, 1) * 100
        + 0.15 * np.clip((df["temp"] - 25) / 22.0, 0, 1) * 100
        + 0.15 * np.clip((55 - df["humidity"]) / 50.0, 0, 1) * 100
        + 0.10 * np.clip(df["wind"] / 75.0, 0, 1) * 100
    )

    # Overall severity = worse of the two hazards + natural noise
    combined_score = np.maximum(flood_score, fire_score) + rng.normal(0, 5.0, len(df))

    df["risk_level"] = pd.cut(
        combined_score,
        bins=[-np.inf, 30, 52, 72, np.inf],
        labels=["Low", "Moderate", "High", "Critical"],
    )

    # Shuffle all rows
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def main():
    out_path = Path(__file__).resolve().parent / "training_data.csv"
    df = generate_dataset()
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")
    print("\nClass distribution:")
    print(df["risk_level"].value_counts())


if __name__ == "__main__":
    main()
