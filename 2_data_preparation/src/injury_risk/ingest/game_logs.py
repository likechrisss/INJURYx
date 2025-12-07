
# Stub for workload; plug in nba_api or bref later.
import pandas as pd
from injury_risk.utils import INTERIM, path, ensure_dirs
def run()->str:
    ensure_dirs(); df=pd.DataFrame(columns=["player_id","season","games","minutes","usage"])
    out=path(INTERIM,"workload.parquet"); df.to_parquet(out,index=False); print("[workload]", out, len(df)); return out
if __name__=="__main__": run()
