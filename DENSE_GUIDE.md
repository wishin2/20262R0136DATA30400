# Dense retrieval: upload and run on course SageMaker

Use the existing `conda_pytorch` notebook/kernel. Keep all files under
`/home/ec2-user/SageMaker/`. Existing BM25 outputs must be retained.

## 1. Upload the update

Upload `dense_update.zip` into the **top level** of JupyterLab's file browser.
In a JupyterLab Terminal:

```bash
cd /home/ec2-user/SageMaker
unzip -o dense_update.zip
```

The update adds dense files inside the existing `final_project/` directory and
updates README.md. It contains no data, credentials, models, or `artifacts/`.
It does not replace the BM25 implementation or BM25 output files.

An empty-output notebook, `final_project/Dense_Run.ipynb`, contains the same
commands below. Open it, select the course PyTorch kernel, and execute each cell
in order, restarting the kernel after installation as instructed.

## 2. Install packages in the notebook

```python
%cd /home/ec2-user/SageMaker/final_project
%pip install -r requirements-dense.txt
```

Use **Kernel > Restart Kernel** once installation finishes. The requirements
pin the Transformers/tokenizer stack and leave the preinstalled PyTorch/CUDA
build in place. You do not need `datasets`, FAISS, API keys or a Hugging Face
account for this public model. Reinstall after each SageMaker stop/start as
required by the course lab environment.

## 3. Check the environment and run offline tests

```python
%cd /home/ec2-user/SageMaker/final_project
import sys
import importlib.metadata as metadata
import torch

print("Python:", sys.version.split()[0])
print("torch:", metadata.version("torch"))
print("transformers:", metadata.version("transformers"))
print("CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

!{sys.executable} -m unittest discover -s tests -v
```

Expected: CUDA `True`, NVIDIA L4, and tests ending with `OK` (18 total).
Offline tests use only synthetic examples and a tiny randomly initialized BERT;
they do not download pretrained weights or process course reviews.

## 4. Warmup: actual pretrained model on the GPU

```python
!{sys.executable} -u run_dense.py \
    --data-dir /home/ec2-user/SageMaker/project_release \
    --split-file artifacts/bm25_baseline/split.json \
    --output-dir artifacts/dense_warmup \
    --warmup-only
```

On first use, the tokenizer and pinned public model checkpoint are downloaded
into `/home/ec2-user/SageMaker/hf/`. Course data is processed locally on AWS and
is not transmitted to a hosted model service. Warmup encodes at most 16 products
and 2 review groups. It checks pooling, aggregation and search. It does **not**
produce a performance score or an official submission. Look for `Warmup passed`.

## 5. Full experiment and CSV

```python
!{sys.executable} -u run_dense.py \
    --data-dir /home/ec2-user/SageMaker/project_release \
    --split-file artifacts/bm25_baseline/split.json \
    --output-dir artifacts/dense_baseline \
    --cache-dir artifacts/dense_cache \
    --student-id 2022190302
```

This encodes all 50,000 catalog products, the same 2,000 validation queries as
BM25, and 19,858 test queries. Each query has five reviews encoded separately.
Approximately 159,290 text inputs are processed (including empty inputs which
are skipped), so it is substantially more work than BM25. Progress shows elapsed
time and a measured ETA for the current encoding/search stage. The initial
model download is separate. No GPU runtime estimate is guaranteed before warmup.

The defaults are batch size 32, maximum 256 tokens per product/per review,
fp16 CUDA encoding with float32 mean pooling, and exact float32 cosine search.
The run evaluates Recall@10/50/100 over the full catalog. The top-100 candidates
are retained for later ranking experiments. The official CSV has only 10 IDs.

Outputs:

```text
artifacts/dense_baseline/
  2022190302_final.csv
  validation_candidates.csv
  test_candidates.csv
  split.json
  metrics.json
  run.json
```

Only upload `2022190302_final.csv` to Kaggle. Describe the submission as
`Dense baseline: Contriever, mean of five review embeddings, cosine similarity`.
Record its actual public score separately; the code does not submit automatically
and does not replace local validation scores with leaderboard scores.

## Interrupted runs, out-of-memory errors, and cache rules

- Existing nonempty output directories are rejected. For a retry, change the
  output name to `artifacts/dense_baseline_02` while keeping the same cache path.
- Completed 256-row embedding shards are hash-checked and reused. The currently
  incomplete shard is recomputed. A successful full rerun can search directly
  from complete caches without reloading the encoder.
- On CUDA out-of-memory, restart the kernel and add `--batch-size 16` (or 8),
  use a new output name, and keep the same cache to reuse completed shards.
- Changes to model revision, precision, token limits, text processing or shard
  size need a **different cache directory**. Changing validation selection (e.g.
  `--validation-limit`) can also invalidate a partially filled validation cache.
  Prefer `--warmup-only` for the first check; it never populates the full cache.
- The embedding cache holds vectors and hashes, no review text. Treat derived
  artifacts as course data and keep them out of GitHub/external LLM services.
- Each run records the source/data hashes, model revision, package versions,
  settings, diagnostics and timings in `run.json`. Save this for the report.
- This script does not stop AWS automatically. Save work and stop the instance
  after the command completes; verify `Stopped` in the console.

## Model and experimental limits

The model is `facebook/contriever`, pinned to revision
`2bd46a25019aeea091fd42d1f0fd4801675cf699`. The publisher describes this checkpoint
as unsupervised pretraining on CC-Net and English Wikipedia, rather than an
Amazon-product fine-tuned checkpoint:
https://github.com/facebookresearch/contriever#pre-trained-models

Mean pooling follows the model card:
https://huggingface.co/facebook/contriever

The implementation adds L2 normalization to use cosine similarity. Each of the
five reviews is mean-pooled separately, normalized, averaged over nonempty
reviews, and normalized again. Long inputs are truncated independently at 256
tokens. Normalization/aggregation are project design choices, not a claim of
optimal settings. `inputs_at_length_limit` counts inputs reaching the cap; it is
not an exact count of truncated inputs.

There is **no fine-tuning in this stage**. Ranking fine-tuning remains a separate
required experiment. Dense retrieval is not guaranteed to outperform BM25.
