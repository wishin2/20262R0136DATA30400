# AWS backup and restore

From the active SageMaker PyTorch kernel or Terminal, run:

```bash
cd /home/ec2-user/SageMaker/final_project
python backup_final.py
```

The program checks final submission, source candidate and three best-checkpoint hashes before making a backup. Originals are preserved. Approximately three model checkpoints plus candidate CSVs worth of free storage are needed. It does not require GPU or external network access.

After `Backup completed`, download all six files from `/home/ec2-user/SageMaker/backup_final_063460/`:

1. results_and_code.zip
2. model_ranker_original.zip
3. model_retriever.zip
4. model_ranker_adapted.zip
5. backup_manifest.json
6. SHA256SUMS.txt

Each model is a separate archive to avoid a single huge download. Raw course files, notebook outputs, credentials, last.pt optimizer-resume checkpoints and regenerated caches are excluded. Training run histories and best.pt checksum sidecars are preserved. These best checkpoints preserve the completed experiment, not an interrupted optimizer state. Keep your original instructor release privately as a separate input.

Place the downloads in `Desktop/bda-code/aws_backup_063460` and run the checked-in `verify_backup.py --backup-dir PATH`. Do not stop relying on AWS as the only copy until verification succeeds. The verification script can additionally extract to a new empty directory with `--restore-dir PATH`.

If an individual download fails, retry only that file. Do not delete any original AWS artifact. A second backup run refuses a nonempty backup directory; select another `--output-dir` if needed.

The original local backup has been verified. A second copy is available in the [Google Drive artifact folder](https://drive.google.com/drive/folders/1Kae3CXn0YgPW9fyFT43RFiH0Uj01jfvJ?usp=sharing); see ARTIFACTS.md for contents and checksum verification. The folder listing is accessible without signing in. Preserve both copies through grading. AWS files under SageMaker persist across Stop/Start, but the course access window is finite. Stop the instance when finished and confirm Stopped.
