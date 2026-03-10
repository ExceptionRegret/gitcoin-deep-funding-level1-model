# Deep Funding Contest - Level I Writeup

## Submission Summary

This submission targets Level I of the Deep Funding Contest: assign weights to the Level I repos relative to `ethereum`, with all repo weights summing to `1`.

The final prediction file is:

- `submission_level1_recommended.csv`

The final selected model is:

- `pairwise_simple_model`

with:

- features from `l1-predictions.csv`
- features from `originality-weights.csv`
- Level III outgoing dependency count derived from `pairs_to_predict.csv`
- pairwise regularization parameter `pairwise_alpha=20`

## Files Used

This model only uses contest files that were available in the local workspace:

- `level1/train.csv`
- `level1/repos_to_predict.csv`
- `level1/l1-predictions.csv`
- `level1/l1-weights.csv`
- `originality-predictions.csv`
- `originality-weights.csv`
- `pairs_to_predict.csv`
- `seedReposWithDependenciesAndWeights.json`

## Problem Framing

The official Level I contest asks for repo weights relative to `ethereum`.

The official scoring description says hidden jury comparisons are aggregated into final weights. That means the problem is not just standard regression. It is closer to learning a latent importance scale that is consistent with human pairwise judgments, then converting that scale into normalized positive weights.

Because the real jury labels are hidden, I treated the public historical trial data as the main calibration signal and the current contest files as priors and features.

## Historical Target Reconstruction

The historical Level I trial file `train.csv` contains:

- `627` pairwise jury comparisons
- `47` unique repos

I reconstructed a historical weight target from `train.csv` by:

1. converting each comparison into a signed log-ratio target using `choice` and `multiplier`
2. fitting latent log-weights with a Huber-loss objective
3. exponentiating and normalizing those fitted values

This produced:

- `trial_l1_reconstructed_weights.csv`

That reconstructed target was then used only as a local calibration proxy. It is not assumed to be identical to the current hidden contest labels.

## Feature Design

I tested only compact contest-source features:

- Level I prior weight and prediction files
- Level II originality files
- simple graph features from Level III data

The most useful signals were:

- `l1-predictions.csv`
- `originality-weights.csv`
- outgoing dependency count from `pairs_to_predict.csv`

The interpretation was:

- `l1-predictions` already encodes an official prior over repo importance
- `originality-weights` helps distinguish repos that deserve more direct credit from those that are more dependency-driven
- outgoing dependency count is a simple structural proxy for ecosystem complexity

## Models Tested

### 1. Conservative baseline

The first baseline simply normalized `l1-weights.csv` over the Level I repo list.

Output:

- `submission_level1_final.csv`

This was safe and valid, but not strong enough.

### 2. Static blend

I then tested a hand-tuned multiplicative blend using:

- `l1-predictions`
- `originality-weights`
- Level III outgoing dependency count

Output:

- `submission_level1_pairwise_static.csv`

This did not improve enough.

### 3. Large pairwise linear model

Next I trained a larger pairwise model against the historical trial comparisons using:

- `l1-weights`
- `l1-predictions`
- `originality-weights`
- `originality-predictions`
- Level III incoming dependency weight
- Level III outgoing dependency count

Output:

- `submission_level1_pairwise_linear.csv`

This improved pairwise residuals, but looked too parameter-heavy relative to the small overlap between the old trial and the current repo universe.

### 4. Compact pairwise model

The final selected model is a smaller pairwise model using only:

- `log(l1-predictions)`
- `logit(originality-weights)`
- `log1p(outgoing dependency count)`

This model was trained on the historical pairwise trial data with stronger regularization and then normalized into final positive weights.

Outputs:

- `submission_level1_pairwise_simple_a20.csv`
- `submission_level1_pairwise_simple_a30.csv`

The `a20` version was selected as the final recommendation.

## Internal Proxy Results

Key local proxy results were:

- `submission_level1_final.csv`
  - overlap-only weight-MAE proxy: `0.650261`
  - full-overlap weight-MAE proxy: `0.578175`
  - pairwise-Huber proxy: `1.415502`
- `submission_level1_pairwise_linear.csv`
  - overlap-only weight-MAE proxy: `0.657964`
  - full-overlap weight-MAE proxy: `0.563247`
  - pairwise-Huber proxy: `1.359523`
- `submission_level1_pairwise_simple_a20.csv`
  - overlap-only weight-MAE proxy: `0.585028`
  - full-overlap weight-MAE proxy: `0.548668`
  - pairwise-Huber proxy: `1.381971`
- `submission_level1_pairwise_simple_a30.csv`
  - overlap-only weight-MAE proxy: `0.585739`
  - full-overlap weight-MAE proxy: `0.551105`
  - pairwise-Huber proxy: `1.383427`

The compact `a20` model was chosen because the contest ultimately scores weight error, not pairwise residual directly. On the reconstructed weight proxies, `a20` was the strongest candidate.

## Final Submission Choice

Final recommended submission file:

- `submission_level1_recommended.csv`

This file currently points to the compact pairwise model with:

- `pairwise_alpha=20`

## Reproducibility

Validation command:

`python .\level1\validate_level1_submission.py --submission submission_level1_recommended.csv`

Generation command:

`python .\level1\generate_level1_submission.py --method pairwise_simple_model --pairwise-alpha 20 --output submission_level1_recommended.csv`

The generated file contains:

- `98` rows
- weights summing to `1`
- exact repo order aligned with `repos_to_predict.csv`

## Limitations

- The real contest jury data is hidden, so no local proxy can guarantee leaderboard performance.
- The historical trial covers only part of the current repo universe.
- The reported proxy scores are calibration tools, not final contest scores.

## Practical Submission Notes

Prize eligibility requires more than the CSV:

- upload the model code with the writeup file attached
- submit the writeup on the Gitcoin governance forum thread mentioned in the official contest text
- ensure the username used for the writeup and the competition submission matches
