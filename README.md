# Does this point belong?

Twelve methods that learn what *usual* data look like and then flag what does not fit, compared on three public datasets under one protocol. The methods never see a label. Labels only decide which points go into the training data, and grade the result.

![What each method considers usual, on synthetic points](docs/figures/landscapes.png)

*The same synthetic points, judged by every method. White is usual, dark blue is unusual. Methods that look at neighbours follow the bent band; methods that assume one centre call the empty middle usual.*

## What the experiments show

**1. The best method depends on the data, and often there is no best one.** Bold values in the table cannot be told apart from the best of their column.

![AUROC of twelve methods on three datasets](docs/figures/benchmark.png)

*The title of each panel says how many of the points are unusual. Five folds, five repeats, default settings, nothing tuned on these datasets.*

<!-- results -->
| Method | Wine, clean | Wine, mixed | Arrhythmia, clean | Arrhythmia, mixed | Speech, clean | Speech, mixed |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Local Outlier Factor | **0.96** | 0.89 | **0.80** | 0.76 | 0.51 | 0.50 |
| k-th neighbour distance | **0.97** | 0.57 | **0.80** | 0.77 | 0.49 | 0.48 |
| Mahalanobis, robust (MCD) | **0.97** | **0.97** | **0.80** | 0.76 | 0.52 | 0.49 |
| Mahalanobis, shrinkage | **0.97** | 0.69 | 0.78 | 0.75 | 0.51 | 0.49 |
| PCA residual | **0.96** | 0.32 | 0.78 | 0.75 | **0.58** | **0.53** |
| Integrated rank depth (IRW) | 0.92 | 0.77 | **0.80** | 0.77 | 0.48 | 0.48 |
| Affine-invariant IRW | **0.98** | 0.67 | 0.78 | 0.75 | 0.51 | 0.50 |
| Random Tukey depth | 0.58 | 0.53 | 0.74 | 0.73 | 0.48 | 0.48 |
| Projection outlyingness | **0.96** | 0.89 | 0.79 | 0.76 | 0.47 | 0.47 |
| ECOD | **0.94** | **0.88** | **0.81** | **0.79** | 0.47 | 0.47 |
| Isolation Forest | **0.93** | 0.81 | **0.82** | **0.80** | 0.47 | 0.46 |
| One-class SVM | **0.96** | 0.69 | **0.80** | 0.77 | 0.47 | 0.47 |
<!-- /results -->

On Wine, almost every method works. On Arrhythmia, almost all of them land near 0.8, and Isolation Forest and ECOD hold up best. On Speech, almost all of them guess, and the slight lead of the PCA residual is far too small to be useful.

**2. Unusual points hidden in the training data can turn a good method upside down.** On Wine, the PCA residual falls from 0.96 to 0.32, which is worse than guessing, and the neighbour distance falls from 0.97 to 0.57. The robust Mahalanobis distance stays at 0.97: it was built to ignore a contaminated minority.

The number of neighbours k shows what goes wrong. The training data hold eight wines of the foreign variety, close to each other. A new one finds enough of them nearby and looks perfectly normal, unless k is clearly larger than eight:

![AUROC against the number of neighbours](docs/figures/neighbours.png)

**3. The units of the features matter, and raw units can win by luck.** In Wine, one feature of 13 carries 99.5 % of the raw variance, because it is measured in the hundreds. That same feature happens to separate the foreign variety almost perfectly (AUROC 0.999 on its own), so several methods look better without scaling. PCA instead treats this feature as the main direction, ignores it, and gets worse. Affine-invariant IRW gives the same answer either way, as designed.

![AUROC with and without scaling](docs/figures/scaling.png)

**4. A high score can have the wrong reason.** On Speech, nearly every method guesses. LOF with k = 2 reaches 0.86, which looks like a breakthrough. But two thirds of the usual points in Speech come in pairs, each the other's closest neighbour, and LOF partly detects *a point whose partner is missing*. Keeping partners out of the training data costs it about a third of its lead over guessing:

<!-- pairs -->
| Method | Partner may be in training | Partner kept out | Difference (95 % interval) |
| --- | :---: | :---: | :---: |
| `lof(k=2)` | 0.86 | 0.74 | +0.11 (+0.09 to +0.13) |
| `lof(k=5)` | 0.64 | 0.60 | +0.04 (+0.03 to +0.05) |
| `lof(k=20)` | 0.51 | 0.50 | +0.01 (+0.01 to +0.02) |
| `knn(k=2)` | 0.61 | 0.55 | +0.06 (+0.05 to +0.07) |
| `knn(k=5)` | 0.49 | 0.48 | +0.01 (+0.00 to +0.01) |
| `pca` | 0.58 | 0.53 | +0.05 (+0.04 to +0.06) |
<!-- /pairs -->

The pairs may be recordings of the same person, but the dataset does not say, so this stays a guess. k = 2 was also noticed after seeing the results, so 0.86 is not a fair estimate for new data.

## Methods

<!-- methods -->
| Family | Method | Name | The question it asks | Paper |  |
| --- | --- | --- | --- | --- | --- |
| Neighbours | Local Outlier Factor | `lof` | Is the point in a sparser spot than its neighbours are? | [Breunig et al., 2000](https://www.dbs.ifi.lmu.de/Publikationen/Papers/LOF.pdf) |  |
| Neighbours | k-th neighbour distance | `knn` | How far is the k-th closest known point? | [Ramaswamy et al., 2000; Sun et al., 2022](https://proceedings.mlr.press/v162/sun22d.html) | new |
| Covariance | Mahalanobis, robust (MCD) | `mcd` | How far from the centre, in units of the spread of the most compact half of the data? | [Rousseeuw and Van Driessen, 1999](https://doi.org/10.1080/00401706.1999.10485670) |  |
| Covariance | Mahalanobis, shrinkage | `ledoit-wolf` | The same distance, with a covariance that stays stable when features outnumber samples. | [Ledoit and Wolf, 2004](https://doi.org/10.1016/S0047-259X%2803%2900096-4) | new |
| Covariance | PCA residual | `pca` | How much of the point is lost when it is redrawn from the main directions of the data? | [Shyu et al., 2003](https://homepages.laas.fr/owe/METROSEC/DOC/FDM03.pdf) | new |
| Depth | Integrated rank depth (IRW) | `irw` | Averaged over directions, how much data lies beyond the point? | [Ramsay et al., 2019; Colombo et al., 2022](https://arxiv.org/abs/2211.13527) |  |
| Depth | Affine-invariant IRW | `ai-irw` | IRW after removing the scale and correlation of the features. | [Clémençon et al., 2023](https://doi.org/10.1214/23-EJS2189) | new |
| Depth | Random Tukey depth | `halfspace` | In the worst direction, how much data lies beyond the point? | [Cuesta-Albertos and Nieto-Reyes, 2008](https://arxiv.org/abs/0707.0167) | new |
| Depth | Projection outlyingness | `projection` | In the worst direction, how many robust deviations from the median? | [Zuo and Serfling, 2000](https://doi.org/10.1214/aos/1016218226) | new |
| Per feature | ECOD | `ecod` | Summed over features, how far out in the tail is each value? | [Li et al., 2022](https://arxiv.org/abs/2201.00382) | new |
| Boundary | Isolation Forest | `iforest` | How few random cuts does it take to separate the point from the rest? | [Liu et al., 2008](https://doi.org/10.1109/ICDM.2008.17) | new |
| Boundary | One-class SVM | `ocsvm` | On which side of a smooth border around the known data does the point fall? | [Schölkopf et al., 2001](https://doi.org/10.1162/089976601750264965) | new |
<!-- /methods -->

All of them assume a single group of known data without class labels, which is the simplest form of the open-set problem.

## Try it

You need [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/JacobChojnacki/openset_ml_analysis
cd openset_ml_analysis
uv sync
uv run openset download                      # fetches three datasets, verifies their checksums
uv run openset run configs/neighbours.toml   # about a minute
uv run openset report                        # redraws the figures and tables on this page
```

The main comparison, `configs/benchmark.toml`, takes about 15 minutes on four cores. Nearly all of that is the robust Mahalanobis distance on Speech, about a minute per fit.

In Python, every method works the same way:

```python
from openset import create
from openset.data import load

wine = load("wine")
usual = wine.X[~wine.y]

detector = create("knn", k=5).fit(usual[:60])
detector.calibrate(usual[60:90], false_alarm_rate=0.05)  # threshold from usual points it has not seen
detector.predict(wine.X[wine.y])  # True = does not belong
```

An experiment is a small file, checked before anything runs:

```toml
datasets = ["wine", "speech"]
training = ["clean", "mixed"]
detectors = [{ name = "knn", k = 5 }, { name = "irw" }]
```

## How it is built

```
configs/                 one file per experiment
src/openset/
  types.py               the vocabulary: Scores, Placements, Training, Scaling, ...
  detectors/             one interface, one registry, twelve methods
  data/                  download, checksum, load
  experiments/           config, splits, parallel runner, metrics
  reporting/             figures and tables, always drawn from results/*.csv
results/                 result tables behind this page
tests/
```

Adding a method takes one class. Checks of the input, calibration, the command line, the benchmark and the tests pick it up by name:

```python
@register("my-method", About(title="My method", family=Family.NEIGHBOURS, ...))
@dataclass(config=STRICT)
class MyMethod(Detector):
    k: PositiveInt = 5

    def _fit(self, X: Matrix) -> None: ...
    def _score(self, X: Matrix) -> Vector: ...
```

The patterns behind it: *template method* (`Detector`, `ProjectionDetector`), *strategy with a registry* (methods are chosen by name), *adapter* (scikit-learn estimators).

```bash
uv run pytest
uv run mypy          # strict
uv run ruff check .
```

## How it is measured

- **Splits.** Five stratified folds, repeated five times. Every method gets the same ones. Scaling is learned on the training part only.
- **Clean or mixed.** *Clean* training data hold usual points only. *Mixed* data also hold the unusual ones, unmarked. The test folds are the same.
- **AUROC.** The chance that a random unusual point scores higher than a random usual one. It needs no threshold.
- **Intervals.** 95 %, from the spread over the points ([DeLong et al., 1988](https://doi.org/10.2307/2531595)). They say how much the result could change with other points of the same kind. Wine has only ten unusual points, so read its intervals as rough. No correction is made for comparing many methods.
- **Robust Mahalanobis on Arrhythmia** has too few samples for its 274 features: the method needs [more than two per feature](https://arxiv.org/abs/1709.07045), and here there are fewer. Its result there is shown for completeness.

## Since 2024

This started in 2024 as a university lab project with LOF, Mahalanobis distance and IRW depth in three notebooks. In 2026 the code was rewritten, nine methods were added, and three flaws in the evaluation were fixed:

- ROC curves were drawn from yes/no answers instead of scores, which hid most of what the methods knew. LOF on Arrhythmia was reported as 0.65; the same model and split give 0.79 from its scores.
- The Wine test set held a single unusual wine. Now every point is tested.
- Thresholds and neighbour counts were chosen by looking at the labels. Now nothing is.

The old notebooks are in the git history.

## Data

The datasets come from [ODDS](https://odds.cs.stonybrook.edu/): [Wine](https://odds.cs.stonybrook.edu/wine-dataset/), [Arrhythmia](https://odds.cs.stonybrook.edu/arrhythmia-dataset/) and [Speech](https://odds.cs.stonybrook.edu/speech-dataset/). They are downloaded from public mirrors ([ADBench](https://github.com/Minqi824/ADBench), [PyOD](https://github.com/yzhao062/pyod)) and are not part of this repository.
