import numpy as np
import pandas as pd

targets = ["is_action", "is_comedy", "is_romance"]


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
    df = df.dropna(subset=targets).drop_duplicates()
    x = df.drop(columns=targets)
    y = df[targets] if len(targets) > 1 else df[targets[0]]
    return x, y
