# Supervised retrieval improvement (optional experiment)

Observed validation bottleneck: hybrid candidate Recall@50=0.5750 and
Recall@100=0.6655. A reranker restricted to those pools cannot exceed their
coverage. This experiment trains the retrieval encoder using the provided gold
pairs, then reuses the existing trained cross-encoder on a larger candidate pool.
The target is improved recall, not a guarantee of Recall@10=0.7.

All implementation tests use synthetic data. Real course reviews are processed
only by the user's local/AWS programs, never sent to external model APIs.

## Upload and install

Upload `retrieval_finetune_update.zip` to the JupyterLab top level. In Terminal:

```bash
cd /home/ec2-user/SageMaker
unzip -o retrieval_finetune_update.zip
```

Open `final_project/Retrieval_Finetune.ipynb` with the course PyTorch kernel.
The package stack is unchanged. Install `requirements-retrieval.txt` if needed;
restart the kernel after installing. Keep all prior artifacts. New outputs live
in different directories and do not replace previous submissions/checkpoints.

## 1. Tests and warmup

The notebook runs the three new synthetic tests. They cover duplicate-positive
masking, independent query/product inputs, actual gradients, interruption/resume,
full prediction, and applying the old ranker to the new candidates.

```python
subprocess.run([
    sys.executable, '-u', 'supervised_retrieval.py',
    '--data-dir', '/home/ec2-user/SageMaker/project_release',
    '--output-dir', 'artifacts/retriever_warmup', '--warmup-only'
], check=True)
```

First use creates a new token cache `artifacts/retriever_tokens`. Product budget
is 253 tokens. Query budget is 256 tokens shared equally across all five reviews,
with four review separators. These are independent encodings, not one joint pair.
Warmup performs one small contrastive update and discards those weights.

If GPU memory is insufficient, use a new warmup output name and reduce
`--encoder-chunk 16` to 8. Reducing chunk size preserves the number of in-batch
negative examples; reducing `--batch-size` also reduces those negatives.
Use the same chosen settings for full training. Changing training settings
requires a fresh run, not resume of a differently configured checkpoint.

## 2. One-epoch supervised retrieval training

```python
subprocess.run([
    sys.executable, '-u', 'supervised_retrieval.py',
    '--mode', 'train',
    '--data-dir', '/home/ec2-user/SageMaker/project_release',
    '--output-dir', 'artifacts/retriever_training'
], check=True)
```

Starts from the original pinned `facebook/contriever` weights, not the joint
cross-encoder weights. The query and product encoders share the transformer.
Mean pooling, L2 normalization, cosine logits divided by temperature 0.05.
Loss is the mean of query-to-document and positive-document-to-query
cross-entropies. There are 32 queries per batch, their 32 positive products and
one hard-negative product per query. Other positives/hard negatives form in-batch
negatives. Duplicate occurrences of a positive ID are masked from negatives.

Hard negatives are sampled from the existing training-only hybrid top 50.
The same 18,000/2,000 split is retained. Validation labels are not used for
training/negative construction; test labels are never available.

Defaults: 1 epoch, AdamW LR 1e-5, weight decay .01, 10% warmup and linear decay,
gradient clip 1, gradient accumulation 2, CUDA fp16/loss scaling, gradient
checkpointing, encoder microbatches of 16 sequences. The whole backbone is
trainable. Queries use balanced concatenation here, unlike the original dense
baseline's mean of separately encoded review embeddings. This is a documented
design change, not a claim that architecture changes alone improve accuracy.

The end of each epoch re-encodes all 50,000 products and 2,000 validation queries
and evaluates full-catalog retrieval. Check `Trained retriever validation`.
Best checkpoint is selected by candidate Recall@100, breaking ties by Recall@10.
This prioritizes candidate coverage for the following reranker. Actual metrics
and settings are saved in the run log; the target is not guaranteed.

Completed updates are checkpointed every 100 optimizer steps and before/after
validation. For interruption, append `--resume` to the same training command
with unchanged settings/output. No completed run is overwritten. If no valid
last.pt exists, restart with a new output directory. Checkpoints are hash-checked
and should only be loaded from this project's own training runs.

## 3. Generate trained-retriever validation/test candidates

```python
subprocess.run([
    sys.executable, '-u', 'supervised_retrieval.py', '--mode', 'predict',
    '--data-dir', '/home/ec2-user/SageMaker/project_release',
    '--checkpoint', 'artifacts/retriever_training/best.pt',
    '--output-dir', 'artifacts/dense_supervised',
    '--student-id', '2022190302'
], check=True)
```

Uses the **new** token representation and trained weights consistently for all
50,000 products and validation/test queries. Saves top-100 lists and a separate
dense top-10 CSV. Output manifest explicitly records that the model was trained
on project labels. Embeddings are saved in `artifacts/supervised_dense_cache`.
Use `--resume` after interruption with unchanged paths/settings. This stage is
not cross-encoder reranking and does not require scoring a million joint pairs.

## 4. Validate new candidates with the existing ranker

```python
subprocess.run([
    sys.executable, '-u', 'rerank_supervised.py',
    '--data-dir', '/home/ec2-user/SageMaker/project_release'
], check=True)
```

Reuses the original ranker `artifacts/ranker_training/best.pt` and original
ranker token cache. It does not retrain that model or change its input format.
All source fingerprints and the common validation split are checked.

Candidate sources: BM25, original dense, new trained dense. Equal old-retriever
fusion is included as a baseline. A small fixed grid of candidate weights is
selected on validation candidate Recall@100. The selected top 100 are reranked
by the existing model. Candidate coverage and final Recall@10 are both recorded.

This stage initially evaluates **only validation**. It does not launch the large
test reranking job. If validation fails to exceed both 0.492 (the current locally
validated fusion result) and the new standalone dense Recall@10, no final test
reranking is generated. In that case, compare the new dense CSV with the previous
submission instead of reranking the test set with a worse validation method.

If it improves, run:

```python
subprocess.run([
    sys.executable, '-u', 'rerank_supervised.py',
    '--data-dir', '/home/ec2-user/SageMaker/project_release',
    '--resume', '--predict-test'
], check=True)
```

Validated results are reused. Test reranking scores 100 candidates for each
query, twice the previous 50-candidate workload. Based on the user's measured
42-minute old inference run, plan roughly 80-90 minutes for this test stage,
subject to actual GPU throughput. Training, retrieval generation and validation
are additional stages with their own ETAs. Every 128 test queries is saved; after
interruption rerun the same command with --resume and --predict-test.

Final CSV: `artifacts/rerank_supervised/2022190302_final.csv`.
Description: `Supervised Contriever retrieval + existing fine-tuned cross-encoder`.
Compare actual validation/Kaggle results, keep previous submissions, and preserve
time for the report, repository and deadline checks. The scripts do not stop AWS
or submit to Kaggle automatically.

## Reproduction

`run_supervised.sh` runs these stages on top of completed original baseline and
ranker artifacts, automatically generating test predictions only after validation
passes the threshold. For the full experiment sequence on a fresh checkout:

```bash
python -m pip install -r requirements-retrieval.txt
DATA_DIR=/home/ec2-user/SageMaker/project_release STUDENT_ID=2022190302 bash run_all_supervised.sh
```

The original baseline reproduction command remains available. Retain new best.pt,
training logs, candidate weight search, exact settings and final output links for
the final method. Saved token/embedding caches and checkpoints contain derived
course data and must stay out of external LLM services and GitHub as applicable.
