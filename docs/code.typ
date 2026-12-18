#import "defs.typ": *

= Code architecture

How to run things: see Running. All paths below are relative to `code/`.

== Pipeline

#figure(
  diagram(
    "flowchart LR
    cfg[\"configs/name.toml\"] --> run[\"run.py\"]
    run --> t1[\"train M=16\"]
    run --> t2[\"train M=32\"]
    run --> t3[\"train M=...\"]
    t1 & t2 & t3 --> out[(\"runs/name/M*/\")]
    out --> ev[\"eval.py, pca.py, llc.py\"]
    ev -->|eval.csv, preds, pca, llc| out
    out --> pl[\"plot_*.py\"]",
  ),
  caption: [One config, one run per $M$ (in parallel), then post-hoc eval and
    plots.],
)

== Where things live

#figure(
  spec(
    (auto, auto),
    ("What", "Where"),
    [Config defaults],
    [`Config` in `config.py`],
    [Config overrides],
    [`configs/<name>.toml` (only the keys that differ)],
    [Config of a run],
    [`runs/<name>/M{M}/config.json`],
    [Data],
    [Nowhere: regenerated from seeds (see Data)],
    [Weights],
    [`runs/<name>/M{M}/checkpoints/step-XXXXXX.pt`],
    [Resume state],
    [`runs/<name>/M{M}/latest.pt`],
    [Training loss],
    [`runs/<name>/M{M}/loss.csv`],
    [$DD^((infinity))$ loss logged in training (plateau stopping only)],
    [`runs/<name>/M{M}/loss_inf.csv`],
    [Eval losses, $tcrit(M)$],
    [`runs/<name>/M{M}/eval.csv`],
    [LLC, SGLD loss traces],
    [`runs/<name>/M{M}/llc/step-XXXXXX.npz`],
    [Predictions on $DD^((1))$],
    [`runs/<name>/M{M}/preds_1.npz`],
    [Trajectory PCA],
    [`runs/<name>/pca.npz`],
    [Fine-tuning projected onto the pre-training PCA],
    [`runs/<finetune name>/pca_projected.npz`],
    [Predictions on $DD^((1))_"new"$ (fine-tuning; pre-training at $tcrit(M)$
      only)],
    [`runs/<name>/M{M}/preds_1new.npz`],
    [Distance to ridge, dMMSE and the pre-training $tcrit(M)$ checkpoint],
    [`runs/<name>/distance.npz`],
    [Predictions on $DD^((M))$ / $DD^((M))_"new"$, distance over all $M$ tasks],
    [`runs/<name>/M{M}/preds_M{,new}.npz`, `runs/<name>/distance_M.npz`],
    [Predictions on $DD^((infinity))$, distance on $DD^((infinity))$],
    [`runs/<name>/M{M}/preds_inf.npz`, `runs/<name>/distance_inf.npz`],
    [Plots],
    [Shown on screen; `plot_eval_sweep.py`, `plot_finetune.py`, `plot_pca.py`,
      `plot_pca_finetune.py` and `plot_distance.py` can save PNGs],
  ),
  caption: [Storage.],
)

A sweep is named after its TOML file. Each $M$ in `Ms` becomes its own run
directory. Rerunning resumes; it refuses if the config changed, except for
adding $M$s.

== One run over time

#figure(
  diagram(
    "sequenceDiagram
    participant R as run.py
    participant T as train.py
    participant D as data.py
    participant F as runs/name/M
    participant E as eval.py
    R->>T: config, M
    loop each step t
      T->>D: batch t
      D-->>T: sequences
      T->>F: weights (if t in C)
    end
    E->>F: read weights
    E->>D: eval sets
    E->>F: eval.csv",
  ),
  caption: [Training writes weights; evaluation reads them later.],
)

== Files

- `config.py`: all settings and defaults
- `rng.py`, `data.py`: seeds, tasks, batches, eval sets
- `model.py`: transformer + tokenization (from timaeus-research/icl)
- `train.py`: one run; `run.py`: all $M$s of a config in parallel
- `modal_app.py`: all $M$s of a config on Modal, one GPU each, then `eval.py`
- `eval.py`: checkpoints $->$ `eval.csv`
- `pca.py`: checkpoints $->$ `preds_1.npz` $->$ `pca.npz`; with `--project`,
  fine-tuning checkpoints $->$ `pca_projected.npz`
- `modal_pca.py`: predictions, PCA fit and projection for `full-model` and
  `full-model-finetune` on Modal
- `distance.py`: `preds_1.npz` and fine-tuning checkpoints $->$ `distance.npz`
  for both sweeps; `modal_distance.py`: the same on Modal
- `llc.py`: one checkpoint $->$ `llc/step-XXXXXX.npz`; `sgld.py`: SGLD optimizer
  (from timaeus-research/icl)
- `modal_llc.py`: SGLD calibration sweep and LLC over pre-training or
  fine-tuning on Modal
- `plot_llc_calibration.py`, `plot_llc_over_time.py`: plots for the calibration
  sweep and for the LLC over pre-training or fine-tuning
- `plot_llc_pretrain_finetune.py`: LLC over pre-training and fine-tuning side by
  side for one $M$
- `plot_eval.py`, `plot_loss.py`, `plot_llc_trace.py`: plots for one run;
  `plot_eval_sweep.py`, `plot_pca.py`: for a sweep; `plot_finetune.py`,
  `plot_pca_finetune.py`, `plot_distance.py`: fine-tuning against pre-training
- `tests/`: pytest suite
