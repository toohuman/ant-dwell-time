"""
Configuration module for data processing scripts.
Handles environment-specific data directory paths.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(os.getenv("DATA_ROOT", "data"))
EVENTS_DIR = DATA_DIR / "events"
FEATURES_DIR = DATA_DIR / "features"
FIGURES_DIR = DATA_DIR / "figures"

EXPERIMENTS = ["KA050", "KB050", "KC048"]