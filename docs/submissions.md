# Submission and scoring

Each task card defines the required prediction arrays, answer fields, coordinate order and value domains. Predictions must be referenced by relative paths within the submission directory. Do not submit ground-truth paths or depend on files outside that directory.

Use the public validator with `--check-values full` before submission. It validates artifacts and reported field types but does not compare against hidden answers.

## Fully open tasks

The local evaluator loads only task configurations shipped in `evaluation/configs/tasks.json`. Reference arrays must first be installed through the data manifest. Keep the evaluator, its diagnostics and references separate from the participant workspace. A local result is not automatically a leaderboard submission.

## Task-open tasks

Reference arrays and standard answers for these tasks are not included in the public evaluator. They are scored by the administrator. Local submission validation is available for all public tasks. Hosted evaluation submissions are not currently open.

Withheld means that this benchmark does not distribute the target reference in the public package; it does not assert that the upstream data were never public. Pretrained models are permitted under the stated task policy, without auditing their prior exposure to target data.

## Scientific quality and report consistency

Reported measurements are independently recomputed from the submitted predictions. Integer counts require exact consistency; floating-point comparisons use the tolerances in the task protocol. An inconsistent report fails that consistency item while retaining independently computed segmentation results. Do not interpret a missing or invalid metric as zero performance.

Individual task scores, calibrated probability metrics and aggregate capability measures remain distinct. 
