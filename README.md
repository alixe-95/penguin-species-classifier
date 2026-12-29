# Predict penguin species from measurements and text categories

Open [data/penguins.csv](data/penguins.csv) first. Each row represents one penguin.
The first column is the species we want to predict. The other columns are inputs.
The [Seaborn copy of Palmer Penguins](https://github.com/mwaskom/seaborn-data/blob/master/penguins.csv)
keeps the island and sex as text and leaves missing cells blank.

## Run locally

Use Python 3.12 (tested with 3.12.10). The project uses only the Python standard
library, so you can skip package installation.

From the project directory in PowerShell, create a virtual environment once.
Skip this step if you already have a working `.venv` folder.

```powershell
py -3.12 -m venv .venv
```

If the Windows launcher is unavailable, use `python -m venv .venv` after
checking that `python --version` reports Python 3.12.

Run the pipeline and tests with the environment's Python interpreter.
These commands work without activation. The optional `-B` flag prevents
Python from creating `__pycache__` folders.

```powershell
.\.venv\Scripts\python.exe -B run.py
.\.venv\Scripts\python.exe -B -m unittest -v
```

In VS Code, choose **Python: Select Interpreter** from the Command Palette
and select `.venv\Scripts\python.exe`.

## Project layout

| Folder | Contents |
| --- | --- |
| [data](data/) | Original penguin CSV |
| [pipeline/data_processing](pipeline/data_processing/) | Schema, loading, cleaning, splitting, encoding and scaling |
| [pipeline/models](pipeline/models/) | Classifiers and training |
| [pipeline/evaluation](pipeline/evaluation/) | Accuracy, confusion matrices and file export |
| [tests](tests/) | Pipeline tests |
| `outputs/` | Generated training rows and metrics |

## Follow one penguin through the pipeline

Start with [run.py](run.py). Each numbered step below links to its implementation.
[The schema](pipeline/data_processing/schema.py) defines the feature order. The original dataset.py
and models.py imports still work for existing scripts.

1. [**Load**](pipeline/data_processing/loading.py) the 344 records. The CSV works offline. If missing, the loader downloads it and checks the SHA-256 digest after normalizing line endings.
2. [**Inspect and clean**](pipeline/data_processing/cleaning.py) the blanks. Two records lack all four measurements, so we drop those. Of the 11 records missing sex, nine remain. We mark them as Unknown. The original CSV stays unchanged.
3. [**Split**](pipeline/data_processing/splitting.py) each species with seed 42. We reserve one fifth rounded down per species, giving 275 training and 67 test examples. The target species stays separate from the features.
4. [**Encode**](pipeline/data_processing/encoding.py) island and sex with one column per possible value. The first training example is an Adelie from Dream. Compare its text values with the first row of outputs/train.csv after running the project.

| Input | Columns in order | Values |
| --- | --- | --- |
| Dream | Biscoe, Dream, Torgersen | 0, 1, 0 |
| FEMALE | FEMALE, MALE, Unknown | 1, 0, 0 |

5. [**Scale**](pipeline/data_processing/scaling.py) only measurements. Body mass ranges from 2700 to 6300 g in training, while bill depth ranges from 13.1 to 21.2 mm. To keep grams from dominating distances, subtract each training mean and divide by its training standard deviation. For the first penguin, `(3700 - 4226.45) / 812.81` gives about `-0.65`. Reuse training statistics on the test set.
6. [**Train**](pipeline/models/training.py). The [baseline](pipeline/models/baseline.py) always predicts Adelie, the most common training species. [Nearest centroid](pipeline/models/centroid.py) compares each penguin with the average of each species. [Five nearest neighbors](pipeline/models/knn.py) takes a vote among the five closest training penguins.
7. [**Evaluate**](pipeline/evaluation/metrics.py). Accuracy is the share of correct predictions.
8. [**Save results**](pipeline/evaluation/export.py) writes the scaled training rows to outputs/train.csv and the scores to outputs/metrics.json. In outputs/metrics.json the outer confusion matrix key is the true species and the inner key is the prediction.

| Model | Correct | Accuracy |
| --- | ---: | ---: |
| Constant baseline | 30/67 | 44.8% |
| Nearest centroid | 63/67 | 94.0% |
| Five nearest neighbors | 67/67 | 100% |

Perfect accuracy on this small split does not guarantee success elsewhere.
Island can be a strong clue. Try excluding island and comparing scores on a validation split within the training set.

## Local files and Git

Git tracks the source code, tests, README, Git settings and raw dataset.
[.gitignore](.gitignore) keeps the following folders out of version control.

| Folder | Purpose |
| --- | --- |
| `.venv/` | Your project's Python environment. Keep it to run the commands above. |
| `__pycache__/` | Python's reusable bytecode. Python can recreate it after deletion. |
| `.uv-cache/` | A local cache that the uv package manager can recreate. This project runs without uv. |
| `outputs/` | Each pipeline run replaces `train.csv` and `metrics.json` in this folder. |
