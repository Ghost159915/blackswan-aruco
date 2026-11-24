import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.synthetic import sample_side

N = 1200

for seed in range(5):
    rng = np.random.default_rng(seed)
    sides = np.array([sample_side(rng, 20, 200) for _ in range(N)])
    # expect 30.1% if the draw is right, give or take about 1.3%
    print(f"seed {seed}: under 40 px = {(sides < 40).mean():.1%}")