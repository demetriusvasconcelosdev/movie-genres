import numpy as np
import pandas as pd

from .domain import split_observations, targets


def demo():
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        rng.normal(size=(2000, 5)),
        columns="duration_minutes explosions_count humor_level has_romantic_scene violence_level".split(),
    )
    df[targets] = (
        df[["explosions_count", "humor_level", "has_romantic_scene"]].to_numpy() > 0
    ).astype(int)
    return df


def load(path=None):
    df = pd.read_csv(path) if path else demo()
    return split_observations(df)
