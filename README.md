# Classificação Multirrótulo de Gêneros Cinematográficos

Assign multiple movie genres from narrative and production features using CatBoost.

## Run locally

Use Python 3.12 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python analyze.py
python analyze.py path/to/data.csv
```

The default run uses a reproducible demo dataset. Pass a CSV to replace it. Required target column(s) is_action is_comedy is_romance. All remaining columns become predictors. Demo features include duration_minutes explosions_count humor_level has_romantic_scene violence_level.

Results are written to `output/`. Synthetic examples illustrate the technique only. Do not use demo results to make real-world decisions.
