import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from pathlib import Path
from src.ingestion.pipeline import ingest_batch

# On lance l'ingestion sur le dossier data/raw/
results = ingest_batch(Path('data/raw'))
