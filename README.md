# CHIMERA Phase 1

Research code from CHIMERA 4.0, developed by Lin Jiahao and Lei Li at the National University of Singapore. The release covers multimodal prediction and evaluation for the three CHIMERA-Agent tasks: prostate biopsy recommendation, treatment recommendation, and recurrence after radical prostatectomy.

- `baselines/` contains tabular and multimodal predictors plus the offline training pipeline.
- `neural/` contains fusion models, clinical feature extraction, and censored survival models.
- `evaluation/` contains survival metrics, nested cross-validation, and reasoning metadata evaluation.
- `input/` contains the three task input contracts, including optional PSA for Task 3.
- `scripts/compare_submission_metrics.py` compares two local evaluator reports on paired cases.

The release covers the prediction and evaluation components. Reproducing the official offline submission also requires the challenge agent, deployment assets, authorized inputs and trained checkpoints. Use appropriately authorized local data and keep case-level outputs local. The package is for research use.

## Install and test

Use Python 3.11 or later. Install the neural and development extras to run the synthetic tests.

```sh
python -m pip install -e ".[neural,dev]"
python -m pytest
```

View the command-line options for the offline training and evaluation entry points.

```sh
python -m chimera_agent_baseline.baselines.train --help
python -m chimera_agent_baseline.neural.train_clinical_survival --help
python -m chimera_agent_baseline.evaluation.task3_nested_cv --help
python scripts/compare_submission_metrics.py --help
```

## Attribution and licensing

This work builds on the [official CHIMERA-Agent baseline](https://github.com/DIAGNijmegen/chimera-agent-baseline). [Apache-2.0](LICENSE) covers the project-authored material in this release. See [Third-party notices](THIRD_PARTY_NOTICES.md) for the applicable upstream, dataset and guideline terms.
