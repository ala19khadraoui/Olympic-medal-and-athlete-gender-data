# Paris 2024 Olympics: analytics and medallist prediction

Gradio dashboard (overview, global analysis, athletes, schedule, venues) plus a model that
estimates whether an athlete wins a medal, tracked with Weights & Biases.
Data: https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games

## Run
    pip install -r requirements.txt
    wandb login
    python mlops.py   # once: dataset, sweep, loss curve, model registry
    python app.py

Set `WANDB_API_KEY` to log predictions, latency and feedback from the app.

## Model results (PR-AUC, grouped 5-fold cross-validation; random ranking is about 0.185)
| Model | PR-AUC |
|---|---|
| Logistic regression | 0.279 ± 0.034 |
| Random forest | 0.300 ± 0.057 |
| Tuned logistic regression (C = 0.1), used in the app | 0.288 |

The app shows calibrated probabilities.

## Limitations
- The signal is weak: individual predictions are unreliable.
- C was chosen on the same folds that score it, so 0.288 may be optimistic.
- Teams are approximated by country, discipline and gender.
- Venue coordinates are approximate and cover the Paris region only.
- The dataset has no athlete photos.

## Links
- W&B project: TODO
- Live app: TODO
- Video: TODO

## Team contributions
| Member | ML / MLOps | Gradio |
|---|---|---|
| TODO | TODO | TODO |
