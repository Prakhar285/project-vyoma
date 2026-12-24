import numpy as np


def compute_ndwi(tile: np.ndarray) -> np.ndarray:
    """Compute NDWI = (Green - NIR) / (Green + NIR + 1e-6), clipped to [-1, 1]."""
    green = tile[:, :, 0]
    nir = tile[:, :, 1]

    ndwi = np.clip((green - nir) / (green + nir + 1e-6), -1.0, 1.0)
    return ndwi


def compute_nbr(tile: np.ndarray) -> np.ndarray:
    """Compute NBR = (NIR - SWIR) / (NIR + SWIR + 1e-6), clipped to [-1, 1]."""
    nir = tile[:, :, 1]
    swir = tile[:, :, 2]

    nbr = np.clip((nir - swir) / (nir + swir + 1e-6), -1.0, 1.0)
    return nbr


def analyze_change(
    pre_path: str,
    post_path: str,
    hazard_type: str,
    threshold: float | None = None,
    pixel_size_m: float = 10.0,
) -> dict:
    """
    Compare pre- and post-disaster satellite tiles and quantify affected area.
    Matches the Dev 1 <-> Dev 2 data contract.
    """
    pre_tile = np.load(pre_path)
    post_tile = np.load(post_path)

    if pre_tile.shape != post_tile.shape:
        raise ValueError(f"Tile shape mismatch: {pre_tile.shape} vs {post_tile.shape}")

    hazard = hazard_type.strip().lower()

    if hazard == "flood":
        # Compute before_index & after_index using compute_ndwi()
        # Then compute change_map = after_index - before_index
        # Set default threshold to 0.25 if threshold is None
        before_index = compute_ndwi(pre_tile)
        after_index = compute_ndwi(post_tile)
        change_map = after_index - before_index
        cutoff = 0.25 if threshold is None else threshold

    elif hazard == "fire":
        # Compute before_index & after_index using compute_nbr()
        # Remember NBR flips order: change_map = before_index - after_index
        # Set default threshold to 0.27 if threshold is None
        before_index = compute_nbr(pre_tile)
        after_index = compute_nbr(post_tile)
        change_map = before_index - after_index
        cutoff = 0.27 if threshold is None else threshold

    else:
        raise ValueError("hazard_type must be 'flood' or 'fire'")

    # Create a boolean mask where change_map > cutoff
    affected_mask = change_map > cutoff

    # Calculate affected_km2 and severity_pct
    # area of 1 pixel in km² = (pixel_size_m / 1000.0) ** 2
    # np.sum(affected_mask) gives count; np.mean(affected_mask) * 100 gives %
    pixel_area_km2 = (pixel_size_m / 1000.0) ** 2
    affected_km2 = np.sum(affected_mask) * pixel_area_km2
    severity_pct = np.mean(affected_mask) * 100

    return {
        "before_index": before_index,
        "after_index": after_index,
        "change_map": change_map,
        "affected_km2": round(float(affected_km2), 4),
        "severity_pct": round(float(severity_pct), 2),
    }


if __name__ == "__main__":
    flood_res = analyze_change(
        "data/tiles/flood_pre.npy",
        "data/tiles/flood_post.npy",
        "flood",
)
fire_res = analyze_change(
    "data/tiles/fire_pre.npy",
    "data/tiles/fire_post.npy",
    "fire",
)

print(
    "FLOOD ->",
    "Affected km²:",
    flood_res["affected_km2"],
    "| Severity %:",
    flood_res["severity_pct"],
)
print(
    "FIRE  ->",
    "Affected km²:",
    fire_res["affected_km2"],
    "| Severity %:",
    fire_res["severity_pct"],
)
