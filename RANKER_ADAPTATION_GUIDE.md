# One-epoch ranker adaptation to supervised-retrieval candidates

Current observed results: supervised dense validation Recall@10=0.5510 and
Kaggle=0.56883; existing ranker applied to the new candidates gives validation
0.4765 despite candidate Recall@100=0.889. This experiment adapts the existing
ranker to the new candidate/negative distribution. It is a hypothesis to test,
not a guarantee of a target score.

## Upload/install

Upload `ranker_adaptation_update.zip` to the JupyterLab top level, then Terminal:

```bash
cd /home/ec2-user/SageMaker
unzip -o ranker_adaptation_update.zip
```

Open `final_project/Ranker_Adaptation.ipynb` with the course PyTorch kernel.
The package stack is unchanged. Install `requirements-adaptation.txt` and restart
the kernel if needed after a SageMaker stop/start. All prior models, candidates
and submissions are retained. Tests use synthetic data only; course review
processing happens inside the user's AWS/local programs, not external LLM APIs.

## Step 1: prerequisites and tests

The notebook checks original/supervised artifacts and runs the three new
synthetic tests. They verify preparation, original weights actually being loaded
before training, real parameter updates, interruption/resume equality, prediction
gating, and rejection of incorrect initial-model provenance.

Required previous artifacts include:

- `artifacts/ranking_data/` and `artifacts/rerank_supervised/run.json`
- `artifacts/ranker_training/best.pt` and its checksum sidecar
- `artifacts/ranker_tokens/` (original 192/160 token budgets)
- BM25/dense baseline run directories and BM25 index
- `artifacts/dense_cache/catalog/` and `artifacts/dense_cache/ranking_train/`
- `artifacts/retriever_training/best.pt`, supervised dense run/cache and tokens

## Step 2: prepare new candidates and hard-negative pools

```python
subprocess.run([sys.executable, '-u', 'prepare_ranker_adaptation.py',
    '--data-dir', '/home/ec2-user/SageMaker/project_release'], check=True)
```

Reuses the candidate weights selected by the previous validation (currently
BM25/original dense/supervised dense = .25/.25/.5). Recreates the same three-way
fusion for training, validation and test queries. The new training-query
embeddings are calculated once and cached; original query/product embeddings
and supervised product embeddings are reused. BM25 is searched again on training
queries using the original index. No held-out gold labels are inserted into
validation or test candidates.

The split remains the original 18,000 training / 2,000 validation queries.
The prepared candidate depth and reranking depth are 100. Outputs go to
`artifacts/ranking_adapted_data`. Look for `Ranker adaptation preparation completed`.
If interrupted, rerun with identical settings to reuse completed embedding
shards. After completion proceed to training, rather than rerunning preparation.

## Step 3: warmup from the actual old ranker

```python
subprocess.run([sys.executable, '-u', 'run_ranker_adaptation.py', '--mode', 'warmup',
    '--data-dir', '/home/ec2-user/SageMaker/project_release'], check=True)
```

Expect `Loaded previous ranker weights` and `Ranking warmup passed`. This loads
the original best ranker, performs a small update, then discards warmup weights.
Output directory: `artifacts/ranker_adapted_warmup`. For a repeat use a new
`--warmup-dir`. If reducing training/inference batch sizes for memory, keep those
settings consistent in subsequent train/predict commands.

## Step 4: one epoch of adaptation

```python
subprocess.run([sys.executable, '-u', 'run_ranker_adaptation.py', '--mode', 'train',
    '--data-dir', '/home/ec2-user/SageMaker/project_release'], check=True)
```

This starts a **new stage from the old best weights**. It does not overwrite the
old experiment or resume its completed optimizer schedule. Fresh AdamW and
warmup/decay schedule. The exact initial checkpoint hash is recorded; data and
parent split provenance must match.

Defaults:

- One epoch, training seed 43. The held-out split still uses the original seed 42.
- Backbone LR 1e-5, score-head LR 5e-5; weight decay .01, clip 1, warmup 10%.
- One positive, three sampled hard negatives from the new top-100 pool and one
  random negative; shuffled positive position; listwise cross-entropy.
- Original input representation unchanged: query budget 192, product budget 160,
  equal allocation across five reviews; same pooling/head architecture.
- Batch size 4 query groups, gradient accumulation 4, fp16 CUDA, inference batch 32.
- Full backbone remains trainable. Gold is used only for training positives and
  negative exclusion; the 2,000 validation queries are not trained on.

Unchanged text budgets isolate the adaptation from a separate long-context
experiment. `train_ranker.py --init-checkpoint` implements this stage; `--resume`
has the separate meaning of recovering an interrupted stage.

New output: `artifacts/ranker_adapted_training/` (last.pt, best.pt, checksum
sidecars, validation candidates and run.json). Existing token cache is reused.
After training, 2,000 validation queries each have 100 candidates reranked. Look
for `Ranking validation epoch 1: recall@10=...` and `Training completed`.

For interruption, append `--resume` to the same mode=train command with identical
settings. Only work after the last completed checkpoint is recomputed. Changing
batch size/settings requires a fresh --training-dir. Do not run two GPU jobs at
once. Checkpoints are large; keep them in the SageMaker folder and retain enough
disk space.

## Step 5: gated final test prediction

```python
subprocess.run([sys.executable, '-u', 'run_ranker_adaptation.py', '--mode', 'predict',
    '--data-dir', '/home/ec2-user/SageMaker/project_release'], check=True)
```

First checks the adapted model's validation Recall@10 against the strongest saved
dense/fusion baseline (currently 0.5510). If it does not improve, it prints a skip
message and does not run the expensive test prediction. Old results remain intact.

If improved, uses `artifacts/ranker_adapted_training/best.pt` to rerank the new
100-candidate test lists. Runtime should be comparable to the prior estimated
100-candidate job: budget around 80-100 minutes based on the measured 42-minute
50-candidate run, subject to current GPU speed. This is additional to training
and validation. Test results are checkpointed every 128 queries; resume an
interrupted prediction with the same mode=predict command plus --resume.

Final CSV: `artifacts/ranker_adapted/2022190302_final.csv`.
Kaggle description: `Warm-start ranker adaptation on supervised retrieval hard negatives`.
Validate/download the file, then record the actual public score separately from
local validation. No new CSV is produced if the validation gate fails.

## Status checks and reproduction

If notebook output appears frozen, check the actual metadata from a new Terminal:

```bash
cd /home/ec2-user/SageMaker/final_project
python -c 'import json; d=json.load(open("artifacts/ranker_adapted_training/run.json")); print(d["status"], d.get("best_recall_at_10"), d.get("history"))'
nvidia-smi
```

A fresh full experiment sequence can be reproduced using:

```bash
python -m pip install -r requirements-adaptation.txt
DATA_DIR=/home/ec2-user/SageMaker/project_release STUDENT_ID=2022190302 bash run_all_adaptation.sh
```

With previous stages already complete, `run_adaptation.sh` starts at candidate
preparation. Manual notebook stages are preferable for inspecting validation
before final prediction. Preserve exact run configurations, checkpoints and
artifact links for the report/repository. Save and back up before course access
ends, and stop the AWS instance yourself when done.
