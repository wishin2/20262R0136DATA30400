# Optional CPU-only rank fusion

Current observed scores (user-reported): BM25 Kaggle 0.22771, dense 0.27444,
fine-tuned ranker 0.49239. Ranker local validation Recall@10 is 0.4745.
These observations are not a guarantee that fusion will improve test performance.

Upload `fusion_update.zip` to the JupyterLab top level. In a Terminal:

```bash
cd /home/ec2-user/SageMaker
unzip -o fusion_update.zip
```

Open `final_project/Fusion_Run.ipynb`, choose the existing Python/PyTorch kernel,
and execute its two code cells. No new package installation or GPU computation
is needed if the existing project dependencies remain installed. After a stopped
instance has been restarted, install `requirements.txt` first if imports fail.

The script consumes the saved ranker/BM25/dense candidate CSVs and ID/gold-label
information from local AWS files. It loads no models, encodes no reviews, uses no
additional datasets and makes no external API calls. Existing source/data and
prediction hashes are checked before use. Do not upload review data into chat.

It evaluates 46 small weighted RRF configurations on the fixed held-out
validation set, including the unchanged ranker. Ranker depth is restricted to
the candidates actually scored by the cross-encoder (50 by default), while BM25
and dense use their saved candidate depths. Other candidates receive no ranker
contribution. Ties resolve by original catalog order. Kaggle scores are not used
to select parameters.

Default target validation gain is 0.002 (0.2 percentage points). The CSV of the
best configuration is always written; if the gain is below the target, a warning
is printed and `meets_min_gain` is false in run.json. A validation increase is a tuning result,
not an independent test estimate and does not guarantee a Kaggle increase.

Equivalent command from the project directory:

```bash
python -u tune_fusion.py \
  --data-dir /home/ec2-user/SageMaker/project_release \
  --output-dir artifacts/fusion_tuned \
  --student-id 2022190302
```

Expect CPU work on saved rankings, not another training run. Full runtime is
measured in the run summary; it should be much shorter than neural reranking.
Outputs: `validation_search.json` (all configurations), `run.json` (selected
weights, scores, source hashes and timing), and, only on sufficient validation
gain, `2022190302_final.csv` plus `validation_top10.csv`.

If created, upload **artifacts/fusion_tuned/2022190302_final.csv** to Kaggle with
description `Validation-tuned RRF: fine-tuned ranker + BM25 + Contriever`.
Keep previous submissions and report both the settings and the search procedure
honestly. For a repeated run, use a new output directory such as fusion_tuned_02.
