"""Shared settings so every step of the pipeline uses the same paths and dates."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "ar.db"
MODEL_DIR = ROOT / "models"
SQL_DIR = ROOT / "sql"

AS_OF = "2026-11-15"          # "today" for the simulated ledger
TRAIN_END = "2026-03-01"      # invoices issued before this date train the model
SEED = 42
N_CUSTOMERS = 400
N_INVOICES = 6000
