
import pandas as pd
from injury_risk.utils import RAW, INTERIM, ensure_dirs, path
REN = {"Player":"player","Team":"team","Date":"date","Season":"season","Status":"status","Injury":"injury","Games Missed":"games_missed"}
def run()->str:
    ensure_dirs(); fp = path(RAW, "nba_injuries_2016_2025.csv")
    try: df = pd.read_csv(fp)
    except FileNotFoundError: raise SystemExit(f"Missing injuries CSV at {fp}")
    df = df.rename(columns={k:v for k,v in REN.items() if k in df.columns})
    if "date" in df.columns: df["date"]=pd.to_datetime(df["date"], errors="coerce")
    if "games_missed" in df.columns: df["games_missed"]=pd.to_numeric(df["games_missed"], errors="coerce").fillna(0).astype(int)
    if "season" in df.columns: df["season"]=pd.to_numeric(df["season"], errors="coerce").astype("Int64")
    out = path(INTERIM, "injuries.parquet"); df.to_parquet(out, index=False); print("[injuries]", out, len(df)); return out
if __name__=="__main__": run()
