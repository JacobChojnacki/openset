# Does this point belong?

*An old university project, rebuilt. I first wrote it in the spring of 2024, during my master's studies, as an assignment to pass the labs. In 2026 I rewrote and extended it.*

Suppose you have carefully measured more than a hundred wines, all made from two grape varieties. Then someone brings you one more bottle. Is it one of yours, or something else?

You cannot learn what "something else" looks like, because you have never seen it. All you can do is learn what *usual* looks like, and notice when a new bottle does not fit. The same problem appears when a machine makes a sound it never made before, or when a patient has a disease that was not in the training data. It is called open-set or outlier detection.

This project takes twelve methods that try to solve it and tests them on the same three real datasets, under the same rules.

![Twelve methods judge the same point, one after another](docs/figures/opinions.gif)

*Each method answers one question: does the ? belong? 100% means clearly not, 0% means perfectly usual.*

**How to read the picture.** The white dots are the examples a method has seen. It then colours the whole map: blue valleys are places it considers usual, yellow peaks are places it considers strange. The question mark stands in an empty spot between the dots. Some methods say "nobody has ever been there, so it is strange". Others say "it is right in the middle, so it is fine". Neither is wrong, they just understand *usual* differently.

<details>
<summary>In more depth: what exactly is drawn</summary>

The dots are invented, 220 in two dimensions, so that the answer can be seen. Height is the rank of a method's score over the map, because raw scores of different methods have different units. The percentage is the share of 5,000 fresh usual points with a lower score, averaged over 20 random draws of the dots and of the method's own randomness. The PCA residual has to drop one of only two directions here; on the real data below it keeps 90 % of the variance.

</details>

## One number you need: AUROC

Every method gives each point a score: the higher, the stranger. To grade a method, take one unusual point and one usual point at random and ask which of them got the higher score. **AUROC is how often the unusual one wins.**

- **1.0** means always. The method is perfect.
- **0.5** means half of the time. You could flip a coin instead.
- **Below 0.5** means the method is fooled: it finds the unusual points *more* normal than the usual ones.

## What I found

### 1. A few bad examples can ruin a good method

In real life nobody hands you perfectly clean data. A few unusual examples slip into the training set, and nobody notices. So I hid some on purpose, one at a time.

![Ten unusual wines, judged by four methods while more and more of them hide in the training data](docs/figures/hidden.gif)

*Real data: 129 wines, ten of them made from a third variety. Two of the ten are always kept for testing, so at most eight can hide.*

Watch the yellow dots. On the right they are caught, on the left they pass as usual.

- **PCA residual** goes from 0.95 to 0.30. With eight bad examples it is worse than a coin flip, and the very first one already costs it a sixth of its score.
- **Robust Mahalanobis distance** does not move at all. It was designed for this: it looks for the most compact half of the data and ignores the rest.
- **Neighbour distance** can go either way. If it looks at the 20th nearest neighbour it barely suffers. If it looks at the 5th, it drops to 0.55. The next picture shows why.

<details>
<summary>In more depth: how this was measured</summary>

The test folds never change, only the training data do. A larger number of hidden wines always contains the smaller one, so the steps differ only in what was added. The numbers are averages over 20 repeats of five folds; the big table below uses five repeats, so it differs slightly. Blue dots stand for the usual wines, lined up from the least to the most strange. All twelve methods are in [`results/hidden.csv`](results/hidden.csv).

</details>

### 2. Strange points protect each other

![The view of the k-th neighbour distance as k grows](docs/figures/cliff.gif)

*Eight strange points hide together. Ask for fewer than nine neighbours and they vouch for each other.*

This method asks a simple question: how far away is your k-th nearest neighbour? If the answer is "far", you are strange.

Now put eight strange points close together. A ninth one arrives and looks around: eight neighbours, all very near. It seems to be in good company, so it passes. Only when you ask for the ninth neighbour does the method have to look past the group, and suddenly the distance is large.

The landscape on the left is invented, but the curve on the right comes from the real wines. Eight are hidden there too, and the score jumps between k = 7 and k = 9. Local Outlier Factor, the other method that looks at neighbours, has the same weakness: with k = 5 it drops to 0.29 on the wines, with k = 20 it reaches 0.89.

### 3. There is no best method, only a best method for your data

![Every unusual point of three datasets, placed by twelve methods](docs/figures/benchmark.png)

*Each yellow dot is one unusual point. Right = caught, left = missed, spread everywhere = guessing.*

- **Wine** (13 chemical measurements per wine) is easy. Almost every method works.
- **Arrhythmia** (274 measurements per heart recording) is harder. Almost all methods land near 0.8, however different they are. Four of the 66 unusual recordings fool all twelve.
- **Speech** (400 numbers per recording; the unusual ones have a different accent) defeats everybody. The dots are spread from end to end, which is what guessing looks like.

The small † means that the method itself warned about its own calculation there, so do not read too much into those two results.

<details>
<summary>In more depth: all numbers, on clean and on mixed training data</summary>

*Clean* means that the training data hold usual points only. *Mixed* means that the unusual points of the training folds were left in, unmarked.

<!-- results -->
| Method | Wine, clean | Wine, mixed | Arrhythmia, clean | Arrhythmia, mixed | Speech, clean | Speech, mixed |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Local Outlier Factor | **0.96** | 0.89 | **0.80** | 0.76 | 0.51 | 0.50 |
| k-th neighbour distance | **0.97** | 0.92 | **0.80** | 0.78 | 0.48 | 0.48 |
| Mahalanobis, robust (MCD) | **0.97** | **0.97** | 0.80 † | 0.76 † | 0.52 † | 0.49 † |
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

Bold values cannot be told apart from the best of their column. A value can be bold next to a higher plain one when its own uncertainty is larger.

† Read with care: every fit of the robust Mahalanobis distance on Arrhythmia and Speech ended with a warning. Its covariance estimate needs [more than two samples per feature, better five](https://arxiv.org/abs/1709.07045). Arrhythmia has fewer than two, and on Speech the estimation did not settle properly either.

On Arrhythmia, Isolation Forest and ECOD hold up best. On Speech, the slight lead of the PCA residual is far too small to be useful. All settings are defaults and nothing was tuned on these datasets. Both neighbour methods look at 20 neighbours, so that they are compared like with like.

</details>

### 4. The units of your data matter

One of the 13 wine measurements is written in hundreds, most of the others in single digits. To a method that measures distance, the big numbers are almost all there is. Usually that is a problem, so you bring everything to the same scale first.

On Wine something funny happens: without scaling, several methods get *better*. That is luck. The measurement with the big numbers happens to be the one that gives the third variety away.

<details>
<summary>In more depth: every method with and without scaling</summary>

![AUROC with and without scaling](docs/figures/scaling.png)

That one feature carries 99.5 % of the raw variance and reaches an AUROC of 0.999 on its own. The PCA residual gets worse without scaling: PCA treats the feature as the main direction, and the residual only looks at what is left over. Affine-invariant IRW gives the same answer either way, as designed. The robust Mahalanobis distance is left out, because rescaling a feature does not change it either.

</details>

### 5. A great score can have a bad reason

At default settings every method fails on Speech. But let Local Outlier Factor look at only two neighbours, and it suddenly reaches 0.86. It would be easy to stop there and celebrate. I looked closer.

Most usual points in Speech have a twin: a recording that is their closest neighbour, and they are its closest neighbour too. If the twin is in the training data, the point looks normal at once. Unusual points have a twin less often. So the method partly learned to spot a missing twin, not a different accent. When twins are always kept on the same side of the split, 0.86 becomes 0.74.

<details>
<summary>In more depth: the numbers behind the twins</summary>

![AUROC against the number of neighbours](docs/figures/neighbours.png)

Two thirds of the usual points in Speech, and one third of the unusual ones, form pairs in which each is the other's closest neighbour. Keeping partners together costs LOF with k = 2 about a third of its lead over guessing:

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

The pairs may be recordings of the same person, but the dataset does not say, so this stays a guess. k = 2 was also noticed after seeing the results, so neither 0.86 nor 0.74 is a fair estimate for new data.

</details>

### What to take from it

1. Ask how clean your training data are. If you are not sure, start with a method that expects some dirt.
2. If strange points may come in groups, look at more neighbours than such a group could have.
3. Try several simple methods. The most famous one may not be the best one for you.
4. When a score looks too good, find out why before you trust it.

These are lessons from three small datasets, not laws of nature.

## Meet the twelve methods

![What each method considers usual, on the same invented points](docs/figures/landscapes.png)

*The same dots, seen by all twelve. Some follow the bent shape, some see one big bowl.*

They fall into five families, and each family has its own idea of *usual*:

- **Neighbours:** you are usual if others are close to you.
- **Covariance:** you are usual if you are near the centre of the cloud, taking its shape into account.
- **Depth:** you are usual if, from whatever side one looks, there are plenty of points behind you.
- **Per feature:** you are usual if none of your measurements is extreme, checked one by one.
- **Boundary:** you are usual if you are hard to separate from the rest.

<details>
<summary>In more depth: every method, its question and its paper</summary>

<!-- methods -->
| Family | Method | Name | The question it asks | Paper |  |
| --- | --- | --- | --- | --- | --- |
| Neighbours | Local Outlier Factor | `lof` | Is the point in a sparser spot than its neighbours are? | [Breunig et al., 2000](https://www.dbs.ifi.lmu.de/Publikationen/Papers/LOF.pdf) |  |
| Neighbours | k-th neighbour distance | `knn` | How far is the k-th closest known point? | [Ramaswamy et al., 2000; Sun et al., 2022](https://proceedings.mlr.press/v162/sun22d.html) | new |
| Covariance | Mahalanobis, robust (MCD) | `mcd` | How far from the centre, in units of the spread of the most compact half of the data? | [Rousseeuw and Van Driessen, 1999](https://doi.org/10.1080/00401706.1999.10485670) |  |
| Covariance | Mahalanobis, shrinkage | `ledoit-wolf` | How far from the centre, with a spread that stays stable when features outnumber samples? | [Ledoit and Wolf, 2004](https://doi.org/10.1016/S0047-259X%2803%2900096-4) | new |
| Covariance | PCA residual | `pca` | How much of the point is lost when it is redrawn from the main directions of the data? | [Jackson and Mudholkar, 1979](https://doi.org/10.1080/00401706.1979.10489779) | new |
| Depth | Integrated rank depth (IRW) | `irw` | Averaged over directions, how much data lies beyond the point? | [Ramsay et al., 2019; Colombo et al., 2022](https://arxiv.org/abs/2211.13527) |  |
| Depth | Affine-invariant IRW | `ai-irw` | IRW after removing the scale and correlation of the features. | [Clémençon et al., 2023](https://doi.org/10.1214/23-EJS2189) | new |
| Depth | Random Tukey depth | `halfspace` | In the worst direction, how much data lies beyond the point? | [Cuesta-Albertos and Nieto-Reyes, 2008](https://arxiv.org/abs/0707.0167) | new |
| Depth | Projection outlyingness | `projection` | In the worst direction, how many robust deviations from the median? | [Zuo and Serfling, 2000](https://doi.org/10.1214/aos/1016218226) | new |
| Per feature | ECOD | `ecod` | Summed over features, how far out in the tail is each value? | [Li et al., 2022](https://arxiv.org/abs/2201.00382) | new |
| Boundary | Isolation Forest | `iforest` | How few random cuts does it take to separate the point from the rest? | [Liu et al., 2008](https://doi.org/10.1109/ICDM.2008.17) | new |
| Boundary | One-class SVM | `ocsvm` | On which side of a smooth border around the known data does the point fall? | [Schölkopf et al., 2001](https://doi.org/10.1162/089976601750264965) | new |
<!-- /methods -->

*New* marks what was added in 2026. All methods assume a single group of known data without class labels, which is the simplest form of the open-set problem.

</details>

## Try it yourself

You need [uv](https://docs.astral.sh/uv/), which installs Python and everything else for you.

```bash
git clone https://github.com/JacobChojnacki/openset
cd openset
uv sync                                      # installs everything
uv run openset download                      # fetches the three datasets and checks them
uv run openset run configs/neighbours.toml   # runs one experiment, about a minute
uv run openset report                        # redraws every picture and table on this page
```

In your own code, every method works the same way:

```python
from openset import create
from openset.data import load

wine = load("wine")
usual = wine.X[~wine.y]

# 1. Show the method some usual wines.
detector = create("knn", k=20).fit(usual[:60])

# 2. Choose the threshold on wines it has not seen: aim for about 5 % false alarms.
detector.calibrate(usual[60:90], false_alarm_rate=0.05)

# 3. Ask about new wines. True means "does not belong".
detector.predict(wine.X[wine.y])
```

To compare methods, describe the experiment in a small file and pass it to `openset run`. Typing mistakes are found before anything starts:

```toml
datasets = ["wine", "speech"]
training = ["clean", "mixed"]
detectors = [{ name = "knn", k = 20 }, { name = "irw" }]
```

The main comparison, `configs/benchmark.toml`, takes 15 to 25 minutes on four cores. Nearly all of that is the robust Mahalanobis distance on Speech, about a minute per fit.

## For the technically curious

<details>
<summary>How the comparison was kept fair</summary>

- **Labels.** No method ever sees one. Labels only decide which points go into the training data, and grade the result.
- **Splits.** Five stratified folds, repeated five times. Every method gets the same ones. Scaling is learned on the training part only.
- **AUROC** needs no threshold: it only asks whether unusual points are ranked above usual ones.
- **Intervals** are 95 %, from the spread over the points ([DeLong et al., 1988](https://doi.org/10.2307/2531595)). They say how much the result could change with other test points of the same kind, not with other training data. Wine has only ten unusual points, so read its intervals as rough. No correction is made for comparing many methods.

</details>

<details>
<summary>How the code is built, and how to add your own method</summary>

```
configs/                 one file per experiment
src/openset/
  types.py               the vocabulary: Scores, Placements, Training, Scaling, ...
  detectors/             one interface, one registry, twelve methods
  data/                  download, checksum, load
  experiments/           config, splits, parallel runner, metrics
  reporting/             figures, films and tables, always drawn from results/*.csv
results/                 result tables behind this page
tests/                   also check that this page agrees with the results
```

A new method is one class. The command line, the experiments, the checks of the input and the tests then find it by its name:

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

</details>

<details>
<summary>What was wrong in the 2024 version</summary>

The lab assignment had LOF, Mahalanobis distance and IRW depth in three notebooks. In 2026 I rewrote the code, added nine methods and fixed three mistakes in the evaluation:

- ROC curves were drawn from yes/no answers instead of scores, which hid most of what the methods knew. LOF on Arrhythmia was reported as 0.65; the same model and split give 0.79 from its scores.
- The Wine test set held a single unusual wine. Now every point is tested.
- Thresholds and neighbour counts were chosen by looking at the labels. Now nothing is.

The old notebooks are in the git history. The IRW code of 2024 came from the lab materials, so it is not published here; today's version was written anew from the papers.

</details>

## Data and licences

The datasets are not part of this repository. `openset download` fetches the versions prepared by [ODDS](https://odds.cs.stonybrook.edu/) from public mirrors ([ADBench](https://github.com/Minqi824/ADBench), [PyOD](https://github.com/yzhao062/pyod)).

| Dataset | Original source | Licence |
| --- | --- | --- |
| [Wine](https://odds.cs.stonybrook.edu/wine-dataset/) | Aeberhard and Forina, 1992, [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/109/wine) | CC BY 4.0 |
| [Arrhythmia](https://odds.cs.stonybrook.edu/arrhythmia-dataset/) | Guvenir et al., 1997, [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/5/arrhythmia) | CC BY 4.0 |
| [Speech](https://odds.cs.stonybrook.edu/speech-dataset/) | Speech Processing Group, Brno University of Technology; Micenková et al., 2014 | none stated |

ODDS changed the UCI data: it chose which classes count as unusual, kept only ten of the unusual wines, and dropped five categorical features of Arrhythmia.

The code is under the [MIT licence](LICENSE). The typeface in the figures is [Schibsted Grotesk](https://github.com/schibsted/schibsted-grotesk), under the SIL Open Font License.
