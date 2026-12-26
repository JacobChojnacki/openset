# Does this point belong?

*An old university project, rebuilt. First written in the spring of 2024, during master's studies, as an assignment to pass the labs. Rewritten and extended in 2026.*

A program learns what usual examples look like. Then something new arrives: a wine from another grape, a machine that makes an unknown sound, a patient with a disease that was not in the training data. Can the program notice that it does not belong?

This project compares **twelve methods** for this problem on the same three real datasets, under the same rules.

![Twelve methods judge the same point, one after another](docs/figures/opinions.gif)

*White dots are known examples. Blue places look usual to the method, yellow places look strange. The same question mark gets very different answers, because each method defines "usual" in its own way.*

## What came out

The score is **AUROC**: the chance that an unusual point gets a higher score than a usual one. 1.0 is perfect, 0.5 is guessing.

![Ten unusual wines, judged by four methods while more and more of them hide in the training data](docs/figures/hidden.gif)

- **A few bad examples can ruin a good method.** With eight unusual wines hidden in the training data, one method falls from 0.95 to 0.30. A robust one stays at 0.97.
- **Unusual points can hide each other.** When they lie close together, a method that looks at too few neighbours takes them for usual.
- **No method is best everywhere.** On the wines almost all work, on heart recordings most land near 0.8, and on speech recordings all of them are close to guessing.
- **A high score can mislead.** One setting reached 0.86 on speech, partly because many recordings come in pairs. With the pairs kept together, it fell to 0.74.

These are three small datasets, so the conclusions may not hold everywhere. [All results, with pictures](docs/details.md#results)

## Try it

The only requirement is [uv](https://docs.astral.sh/uv/), which installs Python and everything else.

```bash
git clone https://github.com/JacobChojnacki/openset
cd openset
uv run openset download                      # fetches the three datasets
uv run openset run configs/neighbours.toml   # runs one experiment, about a minute
```

In Python, every method works the same way:

```python
from openset import create
from openset.data import load

wine = load("wine")
usual = wine.X[~wine.y]

detector = create("knn", k=20).fit(usual[:60])  # learn from usual wines
detector.calibrate(usual[60:90], false_alarm_rate=0.05)  # aim for about 5 % false alarms
detector.predict(wine.X[wine.y])  # True means "does not belong"
```

## More

- [The twelve methods](docs/details.md#the-twelve-methods), with the question each one asks and its paper
- [How the comparison was kept fair](docs/details.md#how-the-comparison-was-kept-fair)
- [How the code is built, and how to add a method](docs/details.md#how-the-code-is-built-and-how-to-add-a-method)
- [What was wrong in the 2024 version](docs/details.md#what-was-wrong-in-the-2024-version)

## Data and licences

The datasets are not part of this repository. `openset download` fetches the versions prepared by [ODDS](https://odds.cs.stonybrook.edu/) from public mirrors ([ADBench](https://github.com/Minqi824/ADBench), [PyOD](https://github.com/yzhao062/pyod)).

| Dataset | Original source | Licence |
| --- | --- | --- |
| [Wine](https://odds.cs.stonybrook.edu/wine-dataset/) | Aeberhard and Forina, 1992, [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/109/wine) | CC BY 4.0 |
| [Arrhythmia](https://odds.cs.stonybrook.edu/arrhythmia-dataset/) | Guvenir et al., 1997, [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/5/arrhythmia) | CC BY 4.0 |
| [Speech](https://odds.cs.stonybrook.edu/speech-dataset/) | Speech Processing Group, Brno University of Technology; Micenková et al., 2014 | none stated |

The code is under the [MIT licence](LICENSE). The typeface in the figures is [Schibsted Grotesk](https://github.com/schibsted/schibsted-grotesk), under the SIL Open Font License.
