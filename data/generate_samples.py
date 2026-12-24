from pathlib import Path
import numpy as np


def make_flood_tiles(rng: np.random.Generator, size: int = 100):
    """Simulate a 100x100 river valley before and after a flood."""
    # Coordinate grids (y: rows 0..99, x: cols 0..99) so we can draw curves/circles
    y, x = np.ogrid[:size, :size]

    # Base healthy land/vegetation reflectance: [Green, NIR, SWIR]
    green = rng.normal(0.09, 0.015, (size, size))
    nir   = rng.normal(0.42, 0.03, (size, size))
    swir  = rng.normal(0.16, 0.02, (size, size))

    # A winding river running top-to-bottom
    river_center = 50 + 12 * np.sin(y / 12.0)
    pre_river = np.abs(x - river_center) < 6

    # Water reflects Green slightly higher, strongly absorbs NIR & SWIR
    green_pre, nir_pre, swir_pre = green.copy(), nir.copy(), swir.copy()
    green_pre[pre_river] = rng.normal(0.16, 0.015, np.sum(pre_river))
    nir_pre[pre_river]   = rng.normal(0.04, 0.01, np.sum(pre_river))
    swir_pre[pre_river]  = rng.normal(0.03, 0.01, np.sum(pre_river))

    # Post-flood: river widens + a low-lying pocket floods
    flood_pocket = ((x - 32) ** 2 + (y - 68) ** 2) < 16 ** 2
    post_water = (np.abs(x - river_center) < 20) | flood_pocket

    green_post, nir_post, swir_post = green.copy(), nir.copy(), swir.copy()
    green_post[post_water] = rng.normal(0.18, 0.02, np.sum(post_water))
    nir_post[post_water]   = rng.normal(0.05, 0.015, np.sum(post_water))
    swir_post[post_water]  = rng.normal(0.04, 0.01, np.sum(post_water))

    pre_tile  = np.clip(np.stack([green_pre, nir_pre, swir_pre], axis=-1), 0.01, 1.0).astype(np.float32)
    post_tile = np.clip(np.stack([green_post, nir_post, swir_post], axis=-1), 0.01, 1.0).astype(np.float32)
    return pre_tile, post_tile


def make_fire_tiles(rng: np.random.Generator, size: int = 100):
    """Simulate a 100x100 forest region before and after a wildfire."""
    y, x = np.ogrid[:size, :size]

    # Dense healthy forest: high NIR, low SWIR
    green_pre = rng.normal(0.07, 0.012, (size, size))
    nir_pre   = rng.normal(0.48, 0.03, (size, size))
    swir_pre  = rng.normal(0.12, 0.018, (size, size))

    green_post, nir_post, swir_post = green_pre.copy(), nir_pre.copy(), swir_pre.copy()

    # Two overlapping circular fire fronts (severe core + moderate outer ring)
    d1 = (x - 45) ** 2 + (y - 52) ** 2
    d2 = (x - 63) ** 2 + (y - 40) ** 2

    severe_burn   = (d1 < 14 ** 2) | (d2 < 10 ** 2)
    moderate_burn = ((d1 < 22 ** 2) | (d2 < 16 ** 2)) & (~severe_burn)

    # Charred ground: NIR crashes, SWIR spikes
    green_post[severe_burn] = rng.normal(0.04, 0.01, np.sum(severe_burn))
    nir_post[severe_burn]   = rng.normal(0.08, 0.015, np.sum(severe_burn))
    swir_post[severe_burn]  = rng.normal(0.36, 0.025, np.sum(severe_burn))

    green_post[moderate_burn] = rng.normal(0.06, 0.01, np.sum(moderate_burn))
    nir_post[moderate_burn]   = rng.normal(0.20, 0.02, np.sum(moderate_burn))
    swir_post[moderate_burn]  = rng.normal(0.24, 0.02, np.sum(moderate_burn))

    pre_tile  = np.clip(np.stack([green_pre, nir_pre, swir_pre], axis=-1), 0.01, 1.0).astype(np.float32)
    post_tile = np.clip(np.stack([green_post, nir_post, swir_post], axis=-1), 0.01, 1.0).astype(np.float32)
    return pre_tile, post_tile


def main():
    tiles_dir = Path(__file__).resolve().parent / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed=42)

    flood_pre, flood_post = make_flood_tiles(rng)
    fire_pre, fire_post   = make_fire_tiles(rng)

    np.save(tiles_dir / "flood_pre.npy", flood_pre)
    np.save(tiles_dir / "flood_post.npy", flood_post)
    np.save(tiles_dir / "fire_pre.npy", fire_pre)
    np.save(tiles_dir / "fire_post.npy", fire_post)

    print("Saved 4 tiles to:", tiles_dir)
    print("flood_pre shape:", flood_pre.shape, "| fire_post shape:", fire_post.shape)


if __name__ == "__main__":
    main()
