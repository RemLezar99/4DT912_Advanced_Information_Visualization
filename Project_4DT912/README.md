# Spotify Music Galaxy

Interactive visual analytics application for exploring music through audio features and 2D projections. Developed for **4DV806 / 4DT912 — Visual Analytics**.

Search for tracks, inspect similar songs, and explore their audio characteristics in a linked visualization. Similarity is calculated using **ten standardized audio features**, not distances in the 2D plot. The application uses local data and does **not** require a Spotify API key.

**Stack:** Python 3.12, FastAPI, React, TypeScript, Vite, and Plotly.

## Run the application

From the repository root, using Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
python -m uvicorn app.main:app --app-dir backend --reload
```

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open the URL printed by Vite (typically `http://localhost:5173`). Node.js and npm are required.

## Data and notebooks

The backend needs the processed Parquet files under `data/processed/` and `data/analytics/`. If they are absent, download the [Spotify Tracks Dataset](https://www.kaggle.com/datasets/saichaitanyareddyai/spotify-tracks-dataset-audio-features), configure its path in the ingestion notebook, and run:

1. `notebooks/01_data_ingestion.ipynb`
2. `notebooks/02_analytical_preprocessing.ipynb`

Install the notebook dependencies separately if needed; see the Task 3 README. Generated data may not be committed to Git.

## Task 3 — Projection evaluation

The five numbered notebooks in `task3/` compare **UMAP, t-SNE, and MDS**, test Euclidean and Manhattan distances, and evaluate neighborhood preservation, parameter choices, and stability. See [`task3/README.md`](task3/README.md) for the execution order and setup instructions.

The current application's original projection is UMAP; Task 3 also evaluates t-SNE for a possible projection selector.
