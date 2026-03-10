# Level I Submission Checklist

Use these exact files:

- prediction CSV: `level1/submission_level1_recommended.csv`
- writeup file: `level1/level1_writeup.docx`

Bundle to upload with model code:

- `level1_submission_bundle.zip`

Inside the code bundle, keep:

- `level1/submission_level1_recommended.csv`
- `level1/generate_level1_submission.py`
- `level1/validate_level1_submission.py`
- `level1/analyze_level1_trial.py`
- `level1/level1_model_notes.md`
- `level1/level1_writeup.docx`
- Level I contest input files used by the code
- root contest files used by the Level I model:
  - `originality-predictions.csv`
  - `originality-weights.csv`
  - `pairs_to_predict.csv`
  - `seedReposWithDependenciesAndWeights.json`

Manual submission steps based on the official contest text already captured in this workspace:

1. Upload `level1/submission_level1_recommended.csv` to the Level I contest submission page.
2. Upload the model code bundle and include `level1/level1_writeup.docx`.
3. Post the writeup on the Gitcoin governance thread:
   - `https://gov.gitcoin.co/t/model-submissions-gg24-deep-funding/25151`
4. Make sure the username on the competition platform and the governance forum is the same.

Final checks before upload:

- CSV row count is `98`
- CSV weights sum to `1`
- writeup file exists as `.docx`
- code bundle contains the exact files listed above
