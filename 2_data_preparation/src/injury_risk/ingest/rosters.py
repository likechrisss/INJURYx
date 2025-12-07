
import pandas as pd, re
from injury_risk.utils import INTERIM, PROCESSED, path, ensure_dirs
def _std(s): 
    if not isinstance(s,str): return "unknown"
    s=re.sub(r"[^a-z0-9]+","_", s.strip().lower()); return re.sub(r"_+","_", s).strip("_")
def run()->tuple[str,str]:
    ensure_dirs()
    inj=pd.read_parquet(path(INTERIM,"injuries.parquet")); inj["player_id"]=inj["player"].map(_std)
    base=inj[["player_id","player","season"]].dropna().drop_duplicates()
    agg=(base.groupby("player_id")["season"].agg(first_season="min", last_season="max", seasons_active="nunique").reset_index())
    names=inj[["player_id","player"]].drop_duplicates("player_id").rename(columns={"player":"display_name"})
    master=agg.merge(names,on="player_id",how="left")
    psi=base.drop_duplicates(["player_id","season"]).sort_values(["player_id","season"]).reset_index(drop=True)
    out1=path(PROCESSED,"players_master.parquet"); out2=path(PROCESSED,"player_season_index.parquet")
    master.to_parquet(out1,index=False); psi.to_parquet(out2,index=False)
    print("[rosters]", out1, len(master), "|", out2, len(psi)); return out1,out2
if __name__=="__main__": run()
