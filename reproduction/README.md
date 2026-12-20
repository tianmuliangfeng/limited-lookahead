# Reproducing the figures and measurements

Start in this directory with Python assertions enabled. Programs are local and offline. Only optional rescoring requires a separately obtained checkpoint, CPU runtime and raw data.

## Figures and the coefficient example

* Run `python -B coefficient.py` with Python 3.11 or newer for the scalar comparison in the corollary on cost per hidden level. It uses the standard library and decimal arithmetic. The analytic matching condition is proved in the article.
* Run `python -B figures.py` with ReportLab and an installed copy of Times New Roman. On Windows the default font directory is the system Fonts directory. Elsewhere set `TNR_DIR` to a directory containing the licensed files `times.ttf`, `timesbd.ttf` and `timesi.ttf`. The script writes `choices.pdf` and `exits.pdf` to the sibling directory `source`. The offline numerical replay runs independently of the figures.
* The diagrams are mathematical examples. The four masses in Figure 1 are 0.83, 0.05, 0.03 and 0.09. Their root groups have masses 0.91 and 0.09. The labels in Figure 2 describe the two explicit inputs in the lower bound. All coordinates, labels and line styles are in `figures.py`. No external picture is used. Both diagrams use [Tsinghua purple](https://vi.tsinghua.edu.cn/gk/xxbz/scgf.htm) (RGB 102, 8, 116). Figure 1 uses solid and dashed strokes for retained and discarded edges. In Figure 2 the biased blocks use white text on purple, so that their positions also remain distinct in grayscale.

## Candidate counts

Read [the replay guide](empirical/README.md) for the inputs, units, SHA-256 digests, diagnostic checks and CSV schema. With Python 3.10.11 and NumPy 2.2.6, run from `empirical` as follows.

```sh
python -B replay.py --out pilot
python -B paired.py pilot
python -B replay.py --dev --out development
python -B paired.py development --dev
```

Keep the two samples separate. The first command also checks the 60-intent comparison and the pilot timings. The paired commands use the same dialogue indices in both field orders. The archived reference scores allow the support checks to be repeated without model inference. See the [development protocol](development/protocol.md) for acquisition. The archive contains no raw dialogue text, model weights, access secrets or runtime binaries.
