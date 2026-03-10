# Level I Model Notes

## Goal

Generate a valid Level I submission for:

- `repo,parent,weight`

such that:

- the official repo/parent rows match `repos_to_predict.csv`
- all weights are non-negative
- the weights sum to `1`

## Historical Training Signal Used

- `train.csv`
  - `627` pairwise jury comparisons
  - `47` unique repos

## Trial Reconstruction Method

Reconstructed historical Level I weights from the pairwise trial data by:

1. converting `choice` + `multiplier` into signed log-ratio constraints
2. fitting latent log-weights with a Huber-loss objective
3. exponentiating and normalizing to recover positive weights

Artifact:

- `trial_l1_reconstructed_weights.csv`

## Current Contest-Source Priors Compared On Overlap

Overlap between current repo universe and reconstructed trial universe:

- `40` repos

Sum of absolute error on that overlap:

- `l1_weight`: `0.654125909024`
- `l1_prediction`: `0.739002313715`
- `originality_weight`: `0.904160732365`
- `originality_prediction`: `0.953040991765`
- `level3_out_degree`: `1.019602878426`
- `level3_in_degree`: `1.447439886938`
- `level3_in_weight`: `1.520364120276`

## Conservative Baseline

Use `l1-weights.csv` as the primary Level I prior, after:

- repo-key normalization
- exact alignment to `repos_to_predict.csv`
- normalization to sum to `1`

Reason:

- it was the strongest contest-source signal on the historical overlap
- it outperformed `l1-predictions.csv`
- more complex blends looked less robust

Artifact:

- `submission_level1_final.csv`

## Upgraded Candidates Added Later

Two stronger Level I candidates were generated after additional testing:

- `submission_level1_pairwise_static.csv`
  - simple static blend using:
    - `l1-predictions`
    - `originality-weights`
    - Level III outgoing dependency count
- `submission_level1_pairwise_linear.csv`
  - pairwise-trained linear model using contest-source features:
    - `l1-weights`
    - `l1-predictions`
    - `originality-weights`
    - `originality-predictions`
    - Level III incoming dependency weight
    - Level III outgoing dependency count
- `submission_level1_pairwise_simple_a20.csv`
  - compact pairwise-trained model using only:
    - `l1-predictions`
    - `originality-weights`
    - Level III outgoing dependency count
  - regularized with `pairwise_alpha=20`
- `submission_level1_pairwise_simple_a30.csv`
  - same compact model family with stronger regularization
  - useful as a smoother backup candidate

## Internal Proxy Comparison Of Current Level I Candidates

- `submission_level1_final.csv`
  - overlap-MAE proxy: `0.9145555816653034`
  - pairwise-Huber proxy: `1.4155017563143046`
- `submission_level1_pairwise_static.csv`
  - overlap-MAE proxy: `0.975203680300284`
  - pairwise-Huber proxy: `1.461647599504337`
- `submission_level1_pairwise_linear.csv`
  - overlap-MAE proxy: `0.9467845136529892`
  - pairwise-Huber proxy: `1.359522909767849`
- `submission_level1_pairwise_simple_a20.csv`
  - overlap-only weight-MAE proxy: `0.585028`
  - full-overlap weight-MAE proxy: `0.548668`
  - pairwise-Huber proxy: `1.381971`
- `submission_level1_pairwise_simple_a30.csv`
  - overlap-only weight-MAE proxy: `0.585739`
  - full-overlap weight-MAE proxy: `0.551105`
  - pairwise-Huber proxy: `1.383427`

## Current Recommendation

Recommended current Level I submission:

- `submission_level1_recommended.csv`

Why:

- it now points to `submission_level1_pairwise_simple_a20.csv`
- this candidate is materially better on the reconstructed weight-error proxies, which are closer to the actual contest scoring rule than pairwise residual alone
- it keeps the model compact and more stable than the earlier over-parameterized pairwise linear blend

## Scripts

- `analyze_level1_trial.py`
- `generate_level1_submission.py`
- `validate_level1_submission.py`

## Key Artifacts

- `submission_level1_final.csv`
- `submission_level1_pairwise_static.csv`
- `submission_level1_pairwise_linear.csv`
- `submission_level1_pairwise_simple_a20.csv`
- `submission_level1_pairwise_simple_a30.csv`
- `submission_level1_recommended.csv`
