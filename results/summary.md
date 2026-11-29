
## nids

| Model | precision | recall | f1 | fpr | roc_auc | pr_auc | recall@fpr=1% | train_seconds |
|---|---|---|---|---|---|---|---|---|
| LogisticRegression | 0.9147 | 0.6206 | 0.7395 | 0.0765 | 0.7774 | 0.8613 | 0.3733 | 3.36 |
| RandomForest | 0.9686 | 0.6253 | 0.76 | 0.0268 | 0.9612 | 0.9646 | 0.4538 | 5.88 |
| LightGBM | 0.9667 | 0.6316 | 0.764 | 0.0287 | 0.9624 | 0.9661 | 0.4334 | 2.69 |
| IsolationForest (unsupervised) | 0.9767 | 0.6161 | 0.7555 | 0.0195 | 0.9419 | 0.954 | 0.5377 | 0.67 |

## nids_modern: UNSW-NB15

| Model | precision | recall | f1 | fpr | roc_auc | pr_auc | recall@fpr=1% | train_seconds |
|---|---|---|---|---|---|---|---|---|
| LogisticRegression | 0.8389 | 0.9404 | 0.8868 | 0.2213 | 0.967 | 0.9754 | 0.7457 | 9.5 |
| RandomForest | 0.8398 | 0.9816 | 0.9052 | 0.2294 | 0.9839 | 0.9879 | 0.8547 | 29.92 |
| LightGBM | 0.8225 | 0.9838 | 0.8959 | 0.2602 | 0.9841 | 0.9884 | 0.8633 | 5.26 |
| IsolationForest (unsupervised) | 0.9588 | 0.2492 | 0.3956 | 0.0131 | 0.8529 | 0.8796 | 0.2402 | 0.83 |

## nids_modern: CIC-IDS2017 (random split)

| Model | precision | recall | f1 | fpr | roc_auc | pr_auc | recall@fpr=1% | train_seconds |
|---|---|---|---|---|---|---|---|---|
| LogisticRegression | 0.912 | 0.9848 | 0.947 | 0.0195 | 0.9959 | 0.9771 | 0.9458 | 42.45 |
| RandomForest | 0.9941 | 0.999 | 0.9965 | 0.0012 | 1.0 | 0.9998 | 0.9999 | 36.91 |
| LightGBM | 0.9949 | 0.9996 | 0.9972 | 0.0011 | 1.0 | 0.9999 | 1.0 | 20.27 |
| IsolationForest (unsupervised) | 0.3453 | 0.0261 | 0.0486 | 0.0102 | 0.9432 | 0.6496 | 0.0244 | 2.61 |

## nids_modern: CIC-IDS2017 (temporal: train Mon-Thu, test Fri)

| Model | precision | recall | f1 | fpr | roc_auc | pr_auc | recall@fpr=1% | train_seconds |
|---|---|---|---|---|---|---|---|---|
| LogisticRegression | 0.9431 | 0.286 | 0.4388 | 0.012 | 0.5655 | 0.6378 | 0.2859 | 16.45 |
| RandomForest | 0.9975 | 0.2821 | 0.4399 | 0.0005 | 0.8102 | 0.7703 | 0.2861 | 32.1 |
| LightGBM | 0.9469 | 0.2287 | 0.3684 | 0.0089 | 0.6333 | 0.6711 | 0.2833 | 18.8 |
| IsolationForest (unsupervised) | 0.3699 | 0.0604 | 0.1038 | 0.0717 | 0.8752 | 0.6749 | 0.0 | 2.51 |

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
