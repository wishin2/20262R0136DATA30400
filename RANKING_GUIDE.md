# Hybrid candidates + fine-tuning with learning-to-rank

Keep the existing BM25/dense run directories and caches. This stage reuses
their data fingerprints, identical held-out split, candidate CSVs and catalog
embeddings. Only the new training-query embeddings must be computed.
All review processing and model training happen locally on the course AWS GPU.
There are no external inference API calls or additional datasets.

## Upload and install

1. Upload `ranking_update.zip` to the JupyterLab top level.
2. In a Terminal:

```bash
cd /home/ec2-user/SageMaker
unzip -o ranking_update.zip
```

3. Open `final_project/Ranking_Run.ipynb` and select the course PyTorch kernel.
4. Execute the installation cell, then use **Kernel > Restart Kernel**.
5. Run the environment/tests cell. Expect CUDA True, NVIDIA L4, prerequisite
   files all present, and 22 tests ending in OK. Tests use only synthetic data.

Equivalent installation:

```python
%cd /home/ec2-user/SageMaker/final_project
%pip install -r requirements-ranking.txt
```

The package versions are the same as the dense stage. The preinstalled
PyTorch/CUDA build is retained. The update adds ranking files and updates README;
it includes no data, artifacts, credentials or model checkpoints.

## Step 1: Fuse candidates and mine training negatives

```python
!{sys.executable} -u prepare_ranking.py \
    --data-dir /home/ec2-user/SageMaker/project_release
```

Defaults reference `artifacts/bm25_baseline`, `artifacts/dense_baseline`,
`artifacts/bm25_index`, and `artifacts/dense_cache`. Source artifacts must be
complete, checksums must match, and the BM25/dense splits must agree.

- Fuse top-100 BM25 and top-100 dense results with equal-weight RRF, constant 60.
- Keep top 100 merged candidates per query. Measure hybrid Recall@10/50/100 on
  the same 2,000 validation queries. This is a retrieval diagnostic, not training.
- Save a standalone hybrid CSV at
  `artifacts/ranking_data/hybrid/2022190302_final.csv` for optional comparison.
- Reuse all 50,000 product embeddings. Encode only the 18,000 training queries
  (five reviews each); completed shards survive interruption.
- Retrieve training BM25/dense candidates and merge them the same way. Gold
  labels are used only in later training group construction, not retrieval.
- Write `artifacts/ranking_data/manifest.json`, split and candidate CSVs.

The first hybrid validation score appears before training-negative mining ends.
Wait for `Ranking preparation completed` before the next step.

On interruption, rerun this preparation command with the same paths/settings.
Once preparation has completed, reuse the directory without running it again.
Changing preparation settings requires a new output directory and appropriate
embedding cache paths if encoder/data settings also change.

## Step 2: Real GPU forward/backward warmup

```python
!{sys.executable} -u train_ranker.py \
    --data-dir /home/ec2-user/SageMaker/project_release \
    --output-dir artifacts/ranker_warmup \
    --warmup-only
```

The first run creates reusable token inputs under `artifacts/ranker_tokens`.
Each of the five reviews receives an equal token budget, so one long review
cannot consume the whole query. It then runs a small training batch and reranks
two held-out queries. Warmup weights are discarded; this is not an experiment
score. Look for `Ranking warmup passed`.

If warmup runs out of GPU memory, restart the kernel, rerun the imports/cd cell,
and use `--batch-size 2 --inference-batch-size 16` with a new warmup output name.
Use these same reduced batch settings for the full training command. Preparation
and token caches can be reused.

## Step 3: Fine-tune (two epochs by default)

```python
!{sys.executable} -u train_ranker.py \
    --data-dir /home/ec2-user/SageMaker/project_release \
    --output-dir artifacts/ranker_training
```

This is actual full-backbone fine-tuning, rather than training a classifier on
frozen embeddings. The default objective is listwise cross-entropy over one
positive + three sampled hard negatives + one random negative. The position of
the positive is shuffled. Hard negatives come from the top 50 fused training
candidates; random negatives come only from the provided catalog. Gold is
excluded from every negative pool. When retrieval misses the gold product, gold
is added **only to that training group**. Validation/test candidates are never
modified using gold labels.

Model: pretrained Contriever transformer, joint query/product attention,
masked-mean pooling and a trainable linear score head with dropout 0.1.
Inputs: `[CLS] five-review tokens [SEP] product tokens [SEP]`, with segment IDs.
Defaults: 192 query tokens (four review separators included), 160 product tokens,
maximum 355 real tokens, padded to a multiple of 8. Longer inputs are truncated.

Training settings: seed 42, AdamW, backbone LR 2e-5, score-head LR 1e-4,
weight decay .01, gradient clip 1, linear schedule with 10% warmup, CUDA fp16
with loss scaling, 4 query groups per batch, accumulation 4, two epochs.
Thus a default batch has 20 pairs, and a full two-epoch run processes about
180,000 training pairs. It also reranks 2,000 x 50 validation pairs per epoch.
Validation queries are excluded from training and negative mining.

Progress includes loss and a stage ETA. CUDA timings are measured on the user's
AWS run; local CPU tests do not establish GPU runtime. If time is limited, choose
`--epochs 1` **before starting** and record that actual setting in the report.

Files in `artifacts/ranker_training`:

- `last.pt`: model, optimizer, scheduler, scaler, RNG states and exact resume
  position. Written every 250 optimizer steps and around epoch validation.
- `best.pt`: model selected by validation Recall@10, not test/Kaggle score.
- `best_validation_candidates.csv`: predictions from the selected model.
- `run.json`: settings, source/data information, loss/validation history.
- Checksum sidecars verify completed checkpoints before loading.

Only load checkpoints generated by this project. Checkpoints can be large;
allow several GB of disk space and keep them under the SageMaker folder.

On interruption, resume with the **same settings and output directory**:

```python
!{sys.executable} -u train_ranker.py \
    --data-dir /home/ec2-user/SageMaker/project_release \
    --output-dir artifacts/ranker_training \
    --resume
```

Wait for `Checkpoint saved` before relying on a resume point. Work after the last
checkpoint is recomputed. If no checkpoint exists, use a new output name for a
fresh attempt. Changing batch size, epochs or training settings requires a fresh
training run; keep preparation/token caches, and point prediction to that new
run's `best.pt`. A completed training run proceeds directly to prediction.

## Step 4: Final test prediction (separate command)

```python
!{sys.executable} -u predict_ranker.py \
    --data-dir /home/ec2-user/SageMaker/project_release \
    --checkpoint artifacts/ranker_training/best.pt \
    --output-dir artifacts/ranker_baseline \
    --student-id 2022190302
```

Each test query's top 50 fused candidates are reranked by the selected model.
This is about 992,900 query/product pairs, so final prediction is substantial
work in addition to training. Every 128 queries, results are saved to
`artifacts/ranker_baseline/parts/`. Resume an interrupted prediction by adding
`--resume` to the same command. Do not simultaneously run training/prediction on
the single GPU.

The top 50 are reordered and the remaining fused candidates retain their order.
The submitted top 10 always comes from the scored candidate pool. Consequently,
hybrid candidate Recall@50 is the maximum possible Recall@10 for this reranker.
Increasing that pool is a separate configuration/experiment with more compute.

Final output:

```text
artifacts/ranker_baseline/2022190302_final.csv
```

Check it with `validate_submission.py`, download, and submit to Kaggle with
description `Hybrid BM25+Contriever candidates; listwise fine-tuned cross-encoder`.
Record its public score separately from local validation. This is the required
fine-tuning-with-learning-to-rank experiment. Compare its actual results to BM25,
dense and the hybrid diagnostic; final method selection follows the evidence.

## Reproduction

On a fresh checkout without existing `artifacts/`, install requirements and run:

```bash
python -m pip install -r requirements-ranking.txt
DATA_DIR=/home/ec2-user/SageMaker/project_release STUDENT_ID=2022190302 bash run_all.sh
```

`run_all.sh` performs BM25, dense, preparation, ranking training and final
prediction. `run_ranking.sh` starts at preparation when baseline artifacts already
exist. For manual retries use the stage commands above. Commands neither submit
to Kaggle nor stop AWS automatically. Save and back up models/results before the
course access ends. Provide code, exact settings, artifact links where needed,
and actual experiment results in the final repository/report.

Package versions and source snapshots are recorded. Dense model provenance and
pinned revision are unchanged from DENSE_GUIDE.md. All data remains subject to
the course privacy policy, including derived tokens and model artifacts.
