"""W&B: dataset artifact, hyperparameter sweep, training curve, model registry.
Run once from the project root after `wandb login`:  python mlops.py"""
import joblib
import pandas as pd
import wandb
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold, cross_validate

PROJECT = "paris2024-medallists"
model = joblib.load("models/medallist_model.joblib")
df = pd.read_csv("data/processed/athletes_clean.csv", parse_dates=["birth_date"])
medallists = pd.read_csv("data/processed/medallists_clean.csv")
df["age"] = (pd.Timestamp("2024-07-26") - df["birth_date"]).dt.days // 365.25
df["main_discipline"] = (df["disciplines"].str.strip("[]")
                         .str.split(",").str[0].str.strip(" '\""))
X = df[["age", "gender", "country_code", "main_discipline"]]
y = df["code"].isin(medallists["code_athlete"])
groups = X["country_code"] + "|" + X["main_discipline"] + "|" + X["gender"]
cv = StratifiedGroupKFold(5, shuffle=True, random_state=42)

# 1. Dataset version
with wandb.init(project=PROJECT, job_type="dataset") as run:
    data = wandb.Artifact("paris2024-data", type="dataset")
    data.add_dir("data/processed")
    run.log_artifact(data)

# 2. Sweep over C
results = {}
def trial():
    with wandb.init(job_type="sweep") as run:
        C = run.config["C"]
        m = clone(model).set_params(logisticregression__C=C)
        ap = cross_validate(m, X, y, cv=cv, groups=groups,
                            scoring="average_precision")["test_score"].mean()
        run.log({"pr_auc": ap})
        results[C] = ap

sweep_id = wandb.sweep({"method": "grid",
                        "metric": {"name": "pr_auc", "goal": "maximize"},
                        "parameters": {"C": {"values": [0.01, 0.1, 0.3, 1, 3, 10]}}},
                       project=PROJECT)
wandb.agent(sweep_id, function=trial, project=PROJECT)
best_C = max(results, key=results.get)

# 3. Training loss curve (same linear model, trained step by step with SGD)
features = clone(model[:-1]).fit_transform(X)
with wandb.init(project=PROJECT, job_type="loss-curve") as run:
    sgd = SGDClassifier(loss="log_loss", random_state=42)
    for epoch in range(30):
        sgd.partial_fit(features, y, classes=[False, True])
        run.log({"epoch": epoch, "train_log_loss": log_loss(y, sgd.predict_proba(features))})

# 4. Final model, artifact and registry
with wandb.init(project=PROJECT, job_type="train", config={"C": best_C}) as run:
    best = clone(model).set_params(logisticregression__C=best_C).fit(X, y)
    joblib.dump(best, "models/medallist_model.joblib")
    art = wandb.Artifact("medallist-model", type="model",
                         metadata={"C": best_C, "pr_auc": results[best_C]})
    art.add_file("models/medallist_model.joblib")
    logged = run.log_artifact(art)
    try:
        run.link_artifact(logged, "wandb-registry-model/paris2024-medallist")
    except Exception as err:
        print("Registry link failed, link it in the W&B website instead:", err)

print("Done. Best C:", best_C, "PR-AUC:", round(results[best_C], 3))
