
import os, pandas as pd
from injury_risk.utils import RAW, INTERIM, ensure_dirs, path
def run()->str:
    ensure_dirs(); fp = path(RAW, "nba_arenas.csv")
    if not os.path.exists(fp): raise SystemExit(f"Missing arenas CSV at {fp}")
    df=pd.read_csv(fp, comment="#").dropna(how="all")
    need={"team","arena","lat","lon","season_start","season_end"}
    if not need.issubset(df.columns): raise SystemExit(f"Arenas CSV must include: {sorted(need)}")
    for c in ["lat","lon"]: df[c]=pd.to_numeric(df[c], errors="coerce")
    df["season_start"]=pd.to_numeric(df["season_start"]).astype(int)
    df["season_end"]=pd.to_numeric(df["season_end"]).astype(int)
    out=path(INTERIM,"arenas.parquet"); df.to_parquet(out,index=False); print("[arenas]", out, len(df)); return out
if __name__=="__main__": run()
