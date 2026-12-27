"""Experiment tracking for the evaluation runs.

Every evaluation can be logged to MLflow, to Weights & Biases, or to both, with the same
parameters and metrics. Both are optional: the assistant itself never imports this file.

- MLflow writes to a local folder (./mlruns by default, or MLFLOW_TRACKING_URI), so it needs
  no account. Open it with `mlflow ui`.
- Weights & Biases runs offline unless WANDB_API_KEY is set, so it never fails on a machine
  without an account. Sync an offline run later with `wandb sync wandb/offline-run-*`.
"""
import os
import subprocess


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def flatten(per, tot, lang_acc, n):
    """Turn the per-language counters from evaluate.run into a flat dict of percentages."""
    def p(a, b):
        return round(100 * a / b, 2) if b else None

    m = {"questions": n, "lang_detection": round(100 * lang_acc, 2)}
    groups = dict(per)
    groups["all"] = tot
    for name, c in groups.items():
        m[f"{name}/top1"] = p(c["top1"], c["in_scope"])
        m[f"{name}/answered_right"] = p(c["answered_right"], c["in_scope"])
        m[f"{name}/answered_wrong"] = p(c["answered_wrong"], c["in_scope"])
        m[f"{name}/in_scope_handed_off"] = p(c["handed_off_in"], c["in_scope"])
        m[f"{name}/out_of_scope_handed_off"] = p(c["handed_off_oos"], c["oos"])
    return {k: v for k, v in m.items() if v is not None}


def log_run(backends, params, metrics, run_name=None):
    """Log one evaluation to each backend in `backends` ("mlflow", "wandb")."""
    params = {**params, "git_commit": git_commit()}
    if "mlflow" in backends:
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
        import mlflow
        mlflow.set_experiment("darija-business-assistant")
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(params)
            # MLflow metric names cannot contain "/", so use "." instead
            mlflow.log_metrics({k.replace("/", "."): v for k, v in metrics.items()})
    if "wandb" in backends:
        import wandb
        mode = "online" if os.environ.get("WANDB_API_KEY") else "offline"
        run = wandb.init(project="darija-business-assistant", name=run_name, config=params,
                         mode=mode, reinit="finish_previous")
        run.log(metrics)
        run.finish()
