# The Acoustic Evolution of Rock and Metal (2000–2023)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/selartx/intro-big-data/blob/main/rock_metal_evolution.ipynb)

Course project for Introduction to Big Data. Using PySpark on a Spotify dataset of about 1.16 million tracks, we study how the audio features of rock and metal subgenres changed over time, whether the subgenres can be separated by sound alone, how genres are connected, and what explains popularity.

## Research questions
| | Question | Method |
|---|---|---|
| RQ1 | How did the audio features change from 2000 to 2023? | Yearly averages, linear trend tests |
| RQ2 | Do the subgenres separate by sound alone? | Spark MLlib K-Means, silhouette, NMI/ARI, PCA |
| RQ3 | What network do the genres form, and are the subgenres converging? | Sound-similarity network, artist-sharing network, modularity, Spearman correlation, convergence trend |
| RQ4 | What explains popularity? | Spark MLlib Random Forest |

Also included: a **Spark Structured Streaming** demo (the data is processed as if it arrived year by year) and an **interactive dashboard** (`outputs/interactive/dashboard.html`).

## How to run
**Nothing needs to be installed.** Click the *Open in Colab* button above, then *Runtime > Run all*. Java, PySpark, the project code and the data are installed and fetched automatically; the first run takes about 5–10 minutes. The last cell downloads all results as a zip file.

To run it on your own computer you need Java 17+ (`pip install -r requirements.txt`). On Windows, Spark may also need `winutils`, so Colab is recommended.

## Folder structure
```
rock_metal_evolution.ipynb   notebook that runs the steps in order and shows the results
src/rockmetal/
    config.py      constants: paths, columns, genre families, colours
    env.py         Java/PySpark setup and the Spark session
    data.py        raw-data processing (Spark), building and loading the processed files
    analysis.py    trends, clustering, convergence, popularity model
    networks.py    sound-similarity network, artist-sharing network
    streaming.py   Spark Structured Streaming demo
    plots.py       report charts (PNG)
    dashboard.py   interactive HTML dashboard
    results.py     saving tables (CSV) and key numbers (JSON)
data_processed/  processed data (committed)
outputs/         results: figures/ (PNG), tables/ (CSV), interactive/ (HTML), results.json
data/, work/     raw data and Spark intermediate files (not committed)
```

## Data
Source: [Spotify 1 Million Tracks (Kaggle)](https://www.kaggle.com/datasets/amitanshjoshi/spotify-1million-tracks)

| File | Content |
|---|---|
| `rock_metal_tracks.parquet` | Rock/metal tracks and their audio features |
| `genre_year_counts.parquet` | All genres: track counts per genre and year |
| `genre_profiles.parquet` | All genres: average (standardised) sound profile |
| `artist_genres.parquet` | All genres: track counts per artist and genre |
| `metadata.json` | Source, creation date, applied filters |

These files were produced by processing the raw data once with PySpark. To rebuild them from the 1.16 million raw rows, set `FORCE_RAW = True` in section 1 of the notebook (or place the CSV in `data/`). The notebook downloads the raw data from Kaggle by itself (no account needed), processes it and rewrites the `data_processed/` files.
