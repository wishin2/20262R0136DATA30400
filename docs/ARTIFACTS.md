# Preserved experiment artifacts

Status: AWS backup has not yet been downloaded/verified in this workspace. Fill the links below after verifying the six local backup files. Do not claim the artifact handoff is complete until these links work for the grader.

| File | Contents | Download URL |
| --- | --- | --- |
| results_and_code.zip | Source snapshot, saved candidate rankings, splits, run settings, training histories and final CSV | Pending |
| model_ranker_original.zip | artifacts/ranker_training/best.pt and its checksum sidecar | Pending |
| model_retriever.zip | artifacts/retriever_training/best.pt and its checksum sidecar | Pending |
| model_ranker_adapted.zip | artifacts/ranker_adapted_training/best.pt and its checksum sidecar | Pending |
| backup_manifest.json | Per-entry SHA-256 and actual environment versions | Pending |
| SHA256SUMS.txt | Download integrity checks | Pending |

The final fusion is not a fourth neural checkpoint. It uses the three saved rank lists and weights ranker=0.50, BM25=0.25, supervised dense=0.25, RRF constant=10. The original ranker checkpoint preserves the parent of the final adapted model.

Checkpoints must be loaded only from this trusted experiment after checksum verification. The loader uses PyTorch serialization for the project's own checkpoints. Instructor datasets, HF/model caches and token/embedding caches are not distributed here. Read the course rules before sharing any derived artifacts; keep review text private.
