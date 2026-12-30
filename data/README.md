# Dataset Directory

Download the competition dataset from Kaggle (**Arabic Medical Question Classification — FITE NLP 2026**) and place the following files directly inside this `data/` folder:

- `train.csv` (58,135 rows — `id`, `question`, `category`)
- `validation.csv` (7,267 rows — `id`, `question`, `category`)
- `test.csv` (7,267 rows — `id`, `question`)
- `sample_submission.csv` (7,267 rows — `id`, `category`)
- `label_mapping.csv` (10 canonical specialties — a copy is already provided in `../results/label_mapping.csv`)

Alternatively, point any training script to an external dataset folder by setting the `NLP_DATA_DIR` environment variable:

```bash
export NLP_DATA_DIR="/path/to/dataset"
```
