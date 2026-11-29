
## nids

| Model | precision | recall | f1 | fpr | roc_auc | pr_auc | recall@fpr=1% | train_seconds |
|---|---|---|---|---|---|---|---|---|
| LogisticRegression | 0.9147 | 0.6206 | 0.7395 | 0.0765 | 0.7774 | 0.8613 | 0.3733 | 3.36 |
| RandomForest | 0.9686 | 0.6253 | 0.76 | 0.0268 | 0.9612 | 0.9646 | 0.4538 | 5.88 |
| LightGBM | 0.9667 | 0.6316 | 0.764 | 0.0287 | 0.9624 | 0.9661 | 0.4334 | 2.69 |
| IsolationForest (unsupervised) | 0.9767 | 0.6161 | 0.7555 | 0.0195 | 0.9419 | 0.954 | 0.5377 | 0.67 |

## logs

| Model | precision | recall | f1 | fpr | roc_auc | pr_auc | recall@fpr=1% | train_seconds |
|---|---|---|---|---|---|---|---|---|
| PCA-SPE (unsupervised) | 0.7619 | 0.9267 | 0.8363 | 0.0088 | 0.9985 | 0.9655 | 0.9274 | 0.0 |
| IsolationForest (unsupervised) | 0.3689 | 0.0107 | 0.0208 | 0.0006 | 0.6626 | 0.0527 | 0.0107 | 0.45 |
| LOF (unsupervised) | 0.7782 | 0.9694 | 0.8633 | 0.0084 | 0.9971 | 0.942 | 0.9694 | 0.02 |
| N-gram next-event (unsupervised, DeepLog-style) | 0.7595 | 0.8025 | 0.7804 | 0.0077 | 0.9952 | 0.8602 | 0.8026 | 0.17 |
| LogisticRegression | 0.958 | 0.9989 | 0.978 | 0.0013 | 0.9996 | 0.9916 | 0.9996 | 0.62 |
| RandomForest | 0.9962 | 0.9993 | 0.9977 | 0.0001 | 1.0 | 0.999 | 1.0 | 4.92 |

## phishing

| Model | precision | recall | f1 | fpr | roc_auc | pr_auc | recall@fpr=1% | train_seconds |
|---|---|---|---|---|---|---|---|---|
| LogisticRegression [all] | 0.893 | 0.9152 | 0.904 | 0.1242 | 0.9587 | 0.9626 | 0.5521 | 1.73 |
| RandomForest [all] | 0.9516 | 0.9632 | 0.9574 | 0.0555 | 0.9912 | 0.9925 | 0.8603 | 2.99 |
| LightGBM [all] | 0.9598 | 0.961 | 0.9604 | 0.0456 | 0.9923 | 0.9935 | 0.8684 | 2.08 |
| LogisticRegression [lexical-only] | 0.8455 | 0.8762 | 0.8605 | 0.1815 | 0.9331 | 0.9418 | 0.486 | 2.08 |
| RandomForest [lexical-only] | 0.9142 | 0.8841 | 0.8989 | 0.094 | 0.9568 | 0.9599 | 0.4932 | 1.89 |
| LightGBM [lexical-only] | 0.9151 | 0.8876 | 0.9012 | 0.0933 | 0.9624 | 0.9688 | 0.6388 | 1.2 |
