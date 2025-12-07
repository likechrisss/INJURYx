
import argparse, yaml, os, joblib, pandas as pd
def main(season, cfg_path):
    cfg=yaml.safe_load(open(cfg_path)); df=pd.read_parquet(cfg["data"]["features_path"]).fillna(0)
    bundle=joblib.load(os.path.join(cfg["artifacts_dir"],"gbm_model.joblib"))
    feats=bundle["features"]; model=bundle["model"]
    cur=df[df["season"]==int(season)].copy()
    if cur.empty: raise SystemExit(f"No rows for season {season}")
    cur["risk_prob"]=model.predict(cur[feats].values)
    cur.sort_values("risk_prob", ascending=False, inplace=True)
    out=f"reports/risk_board_{season}.csv"; cur.to_csv(out, index=False); print("[predict] wrote", out, "rows=", len(cur))
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--season", type=int, required=True); ap.add_argument("--config", default="configs/train.yaml"); a=ap.parse_args(); main(a.season,a.config)
