
import argparse, yaml, os, joblib
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
def main(cfg_path):
    cfg=yaml.safe_load(open(cfg_path))
    df=pd.read_parquet(cfg["data"]["features_path"]).fillna(0)
    feats=cfg["model"]["features"]; y=df[cfg["data"]["labels_col"]].astype(int).values; X=df[feats].values
    params=dict(objective="binary", metric="auc", learning_rate=cfg["model"]["gbm"]["learning_rate"], num_leaves=cfg["model"]["gbm"]["num_leaves"], feature_fraction=cfg["model"]["gbm"]["feature_fraction"], bagging_fraction=cfg["model"]["gbm"]["bagging_fraction"], bagging_freq=cfg["model"]["gbm"]["bagging_freq"], scale_pos_weight=max(1.0,(len(y)-y.sum())/max(1,y.sum())), verbose=-1)
    cv=StratifiedKFold(n_splits=cfg["evaluation"]["n_splits"], shuffle=True, random_state=cfg["evaluation"]["random_state"])
    rocs,prs,bri=[],[],[]; models=[]
    for tr,te in cv.split(X,y):
        dtr=lgb.Dataset(X[tr],label=y[tr]); dte=lgb.Dataset(X[te],label=y[te])
        m=lgb.train(params,dtr,valid_sets=[dte],num_boost_round=500,early_stopping_rounds=50,verbose_eval=False)
        p=m.predict(X[te],num_iteration=m.best_iteration)
        rocs.append(roc_auc_score(y[te],p)); prs.append(average_precision_score(y[te],p)); bri.append(brier_score_loss(y[te],p))
        models.append(m)
    os.makedirs(cfg["artifacts_dir"], exist_ok=True)
    joblib.dump({"model":models[-1],"features":feats}, os.path.join(cfg["artifacts_dir"],"gbm_model.joblib"))
    pd.DataFrame([{"roc_auc":np.mean(rocs),"pr_auc":np.mean(prs),"brier":np.mean(bri)}]).to_csv(os.path.join(cfg["artifacts_dir"],"cv_metrics.csv"), index=False)
    print("[train] done")
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config", default="configs/train.yaml"); a=ap.parse_args(); main(a.config)
