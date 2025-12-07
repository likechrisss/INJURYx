
import os
from dotenv import load_dotenv
load_dotenv()
RAW = os.getenv("DATA_RAW", "1_datasets/raw")
INTERIM = os.getenv("DATA_INTERIM", "1_datasets/interim")
PROCESSED = os.getenv("DATA_PROCESSED", "1_datasets/processed")
def ensure_dirs():
    for d in (RAW, INTERIM, PROCESSED): os.makedirs(d, exist_ok=True)
def path(*parts): return os.path.join(*parts)
