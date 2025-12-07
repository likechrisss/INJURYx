
import argparse, yaml, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score
def rolling(seasons, k):
    s=sorted(seasons); 
    for i in range(k, len(s)): yield s[:i], s[i]
def main(cfg_path):
    cfg=yaml.safe_load(open(cfg_path)); df=pd.read_parquet(cfg["data"]["features_path"]).fillna(0)
    feats=cfg["model"]["features"]; ycol=cfg["data"]["labels_col"]; rows=[]
    seasons=sorted(df["season"].dropna().unique().tolist())
    for tr_seasons, te_season in rolling(seasons, cfg["evaluation"]["rolling_min_train"]):
        tr=df[df.season.isin(tr_seasons)]; te=df[df.season==te_season]
        if tr.empty or te.empty: continue
        Xtr,ytr=tr[feats].values, tr[ycol].astype(int).values; Xte,yte=te[feats].values, te[ycol].astype(int).values
        params=dict(objective="binary",metric="auc",learning_rate=cfg["model"]["gbm"]["learning_rate"],num_leaves=cfg["model"]["gbm"]["num_leaves"],feature_fraction=cfg["model"]["gbm"]["feature_fraction"],bagging_fraction=cfg["model"]["gbm"]["bagging_fraction"],bagging_freq=cfg["model"]["gbm"]["bagging_freq"],scale_pos_weight=max(1.0,(len(ytr)-ytr.sum())/max(1,ytr.sum())),verbose=-1)
        m=lgb.train(params,lgb.Dataset(Xtr,label=ytr),valid_sets=[lgb.Dataset(Xte,label=yte)],num_boost_round=500,early_stopping_rounds=50,verbose_eval=False)
        p=m.predict(Xte,num_iteration=m.best_iteration)
        rows.append({"train_seasons":str(tr_seasons),"test_season":int(te_season),"roc_auc":roc_auc_score(yte,p),"pr_auc":average_precision_score(yte,p),"brier":brier_score_loss(yte,p)})
    out=pd.DataFrame(rows); out.to_csv("reports/metrics_rolling_origin.csv", index=False); print(out.tail())
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config", default="configs/train.yaml"); a=ap.parse_args(); main(a.config)
