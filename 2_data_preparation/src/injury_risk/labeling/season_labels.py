
import pandas as pd, re
from injury_risk.utils import INTERIM, PROCESSED, path, ensure_dirs
def _std(s):
    if not isinstance(s,str): return "unknown"
    s=re.sub(r"[^a-z0-9]+","_", s.strip().lower()); return re.sub(r"_+","_", s).strip("_")
def run()->str:
    ensure_dirs()
    inj=pd.read_parquet(path(INTERIM,"injuries.parquet")); inj["player_id"]=inj["player"].map(_std)
    inj["time_loss"]=(inj.get("games_missed",0).fillna(0)>=1) | (inj.get("status","").astype(str).str.lower().str.contains("out|injury|fracture|sprain|strain|tear|concussion", regex=True))
    labels=(inj.groupby(["player_id","season"])["time_loss"].any().reset_index().rename(columns={"time_loss":"label"}))
    out=path(PROCESSED,"season_labels.parquet"); labels.to_parquet(out,index=False); print("[labels]", out, len(labels)); return out
if __name__=="__main__": run()
