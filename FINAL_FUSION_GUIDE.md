# Final saved-ranking fusion

Upload final_fusion_update.zip to /home/ec2-user/SageMaker and run `unzip -o final_fusion_update.zip` there. Open final_project/Final_Fusion.ipynb using the existing PyTorch environment and execute Steps 1–3.

Uses existing complete artifacts/ranker_adapted (local Recall@10 0.566, public Kaggle 0.58918), dense_supervised, bm25_baseline and ranking_adapted_data. The existing tune_fusion.py checks data fingerprints, preparation provenance, validation splits and saved candidate checksums. No new model, GPU work or external API is involved. Existing checkpoints and predictions are unchanged.

The 46 predefined weighted reciprocal-rank fusion configurations include the ranker-only baseline. Sources are truncated to the actual reranked depth for the ranker. Weights are selected only with the original held-out validation labels; no test labels or Kaggle scores select weights. Reuse of the holdout makes the winning validation result a tuning score, not an independent performance estimate. A minimum 0.002 absolute validation gain is required to generate a new submission.

If submission_created is true, Step 3 independently validates artifacts/fusion_final/2022190302_final.csv: expected query order, row count and ten distinct valid product IDs. Submit manually and compare with 0.58918. Otherwise retain the existing submission. Keep artifacts/fusion_final/run.json and validation_search.json for reporting. A validation gain does not guarantee a Kaggle gain.

CLI after reproducing all previous stages:

```bash
DATA_DIR=/home/ec2-user/SageMaker/project_release bash run_final_fusion.sh
```

Full pipeline: run_all_adaptation.sh followed by run_final_fusion.sh in the same environment with DATA_DIR set. Do not rerun previous expensive stages merely to execute this experiment. Use a new empty output directory if intentionally repeating fusion; the script refuses to overwrite a nonempty directory. Dependencies are the existing requirements.txt. Synthetic fusion tests: `python -m unittest discover -s tests -p test_fusion.py -v`.
