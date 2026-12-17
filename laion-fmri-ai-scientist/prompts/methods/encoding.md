# Method Module: Encoding & Decoding Models

- Fit feature preprocessing, dimensionality reduction, and regularization hyperparameters strictly inside training splits (`TrainOnlyScaler` / nested CV).
- Keep stimulus/trial/subject split boundaries strictly disjoint between train and test, and record a split-disjoint analysis check.
- Compare competing models under identical train/test partitions and hyperparameter budgets.
