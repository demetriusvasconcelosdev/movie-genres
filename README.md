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

## Project structure

Label validation lives in `analysis/domain.py`. The workflow accepts a data source, a training function and a reporting adapter. The CLI connects them and accepts an optional --output directory.

## Verification

Run `python -m unittest discover -s tests` and `python analyze.py` from the repository root.

<!-- fluxo -->
## Análise com dados de demonstração

O modelo avalia cada gênero separadamente, pois um filme pode pertencer a vários gêneros. Leia cada matriz como uma decisão de presença ou ausência daquele gênero.

Execute `python analyze.py` sem argumentos para usar a amostra incluída ou gerada pelo projeto. A execução produz `output/evaluation.png` e grava o resumo em `output/summary.csv`.

**1. Resultados separados por gênero de filme**

![Resultados separados por gênero de filme](docs/fluxo/1.png)
<!-- /fluxo -->
