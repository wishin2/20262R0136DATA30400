# Preserved experiment artifacts

Download all six files from the **[Google Drive artifact folder](https://drive.google.com/drive/folders/1Kae3CXn0YgPW9fyFT43RFiH0Uj01jfvJ?usp=sharing)**. The folder listing was checked without signing in on December 19, 2026 and showed all six expected files. Download the ZIPs as-is; do not use an HTML preview as the file itself.

| File | Contents |
| --- | --- |
| results_and_code.zip | AWS source snapshot, candidate rankings, splits, run settings, training histories and final CSV |
| model_ranker_original.zip | artifacts/ranker_training/best.pt and its SHA-256 sidecar |
| model_retriever.zip | artifacts/retriever_training/best.pt and its SHA-256 sidecar |
| model_ranker_adapted.zip | artifacts/ranker_adapted_training/best.pt and its SHA-256 sidecar |
| backup_manifest.json | Per-entry SHA-256 and actual environment versions |
| SHA256SUMS.txt | SHA-256 checksums for the four ZIPs and manifest |

## Integrity and provenance

The six original AWS downloads were verified locally. All archive checksums, all 135 archive-entry SHA-256 values/CRC checks, and the three checkpoint sidecars passed. The 64 AWS source files matched the source uploaded in GitHub commit `b7e23764805fe46e571b14dff6c9958bf58214b9`; later documentation changes are intentionally outside that preserved snapshot. See [verification summary](../results/backup_verification.json) and [archive checksums](BACKUP_SHA256SUMS.txt).

Cloud ZIP contents have not been downloaded a second time for an independent upload-integrity check. After downloading, use `verify_backup.py` and compare with the checked-in checksums rather than assuming that a visible filename proves byte identity.

The final fusion is not a fourth neural checkpoint. It uses the saved rankings with adapted ranker=0.50, BM25=0.25, supervised dense=0.25 and RRF constant=10. Final held-out tuning Recall@10: 0.6130; reported Kaggle public Recall@10: 0.63460.

Final CSV SHA-256:

```text
5bac583aee583be6e1ef299fed79e26f2fb3a98ed0d3ba827c8c2228f0a6731e
```

## Restore and reproduce

Download all six files into one directory. From the current GitHub checkout:

```bash
python verify_backup.py --backup-dir /path/to/downloaded-backup --restore-dir /path/to/restored-run
```

The restore destination must be new or empty. Copy the restored `artifacts/` directory into the current source checkout. Keep the current checked-in source; the backup also holds the AWS source snapshot for provenance. Instructor data is a separate input and is not bundled.

With the original data, verify exact reconstruction of the submitted CSV from the saved model candidate rankings:

```bash
python -m pip install -r requirements.txt
python reproduce_saved_results.py \
  --data-dir /path/to/project_release \
  --output-dir artifacts/reproduced_final
```

This CPU operation verifies final ranking assembly and the original submission hash; it does not rerun neural inference. For the full training pipeline and each checkpoint-based prediction command, see the root README and stage guides. Missing token/embedding/index caches can be regenerated from the instructor data. Full real-data clean-clone reproduction has not yet been executed in this local workspace.

Verified AWS environment: Python 3.10.20; torch 2.10.0+cu128; NumPy 1.26.4; SciPy 1.13.1; Transformers 4.44.2; tokenizers 0.19.1; huggingface-hub 0.24.7; safetensors 0.4.5; NVIDIA L4, driver 595.112.07.

Only load the project's trusted checkpoints after checksum verification. Instructor datasets, review text, notebook outputs, credentials and token/embedding caches are not distributed in these archives. The original ranker checkpoint preserves the parent of the adapted ranker. The best checkpoints preserve the completed experiment, rather than interrupted optimizer-resume state.
