# The Cost of Limited Lookahead in Probability-Constrained Candidate Generation

**Sixian Zeng** · [Paper and abstract](https://tianmuliangfeng.github.io/papers/limited-lookahead/) · [BibTeX](https://tianmuliangfeng.github.io/papers/limited-lookahead/limited-lookahead.bib)

How many extra candidates must a decoder keep when it has to prune a tree before seeing the probabilities further down? The paper compares expected list sizes on the same tree under the same probability guarantee. A second decision matters when several proposals share a list. A guarantee for one draw can allow too many repetitions in two draws.

This repository reproduces the numerical example in Corollary 6, the two figures and the structured candidate experiments in Section 6. The experiments start from anonymized scores and finite probability trees. **The replay runs offline on a CPU.** No model download, API key or GPU is required.

## Reproduce the results

From the repository root, use a fresh Python 3.11 or 3.12 environment with assertions enabled.

```sh
python -m pip install -r requirements.txt
python -B verify.py --replay
```

The command checks the input files, runs the pilot and development samples separately, computes paired bootstrap intervals and checks the main estimates against the paper. It uses temporary directories for the per-request CSV files. To keep those files, run the [individual commands](reproduction/empirical/README.md#running-the-replay). To check only the downloaded inputs, run `python -B verify.py` with the standard library.

## Reading the output

In Table 5, each of 215 MultiWOZ development dialogues contributes one paired observation averaged over two field orders. **Fresh** constructs a new list for each of two draws. **Shared** constructs one list under the two-draw guarantee and reuses it. A hit means that at least one draw matches the annotated call.

| Shared minus Fresh | Mean difference | Paired 95% interval |
| --- | ---: | ---: |
| Distinct calls checked per dialogue | −0.221 | [−0.248, −0.196] |
| Hit probability, percentage points | −0.330 | [−0.388, −0.276] |

Sharing reduced the mean number of distinct checks from 3.277 to 3.056, a 6.76% reduction computed before rounding. These are candidate counts. The stored timing measurements cover a separate pilot and exclude model scoring.

Under a guarantee for each realized list, looking one split further reduced the candidate count on 9 of the 215 dialogues and left it unchanged on 206. The replay reports this **Roll 1 minus Path** comparison separately.

## Where to look

| Question | Entry point |
| --- | --- |
| How do I check the long-window coefficient in Corollary 6? | Run `python -B reproduction/coefficient.py` with Python 3.11+ and the standard library. The coefficient lies between 0.6833116 and 0.6833122. |
| How are the two tree diagrams drawn? | [Figure instructions](reproduction/README.md#figures-and-the-coefficient-example) and [drawing code](reproduction/figures.py). Drawing requires ReportLab and locally installed Times New Roman fonts. |
| How are candidates selected and counted? | [Prefix decisions](reproduction/empirical/policy.py), [full-information optimization](reproduction/empirical/mixture.py) and [fixed-root continuation](reproduction/empirical/continuation.py). |
| Which inputs produce Tables 3–5? | [Replay guide](reproduction/empirical/README.md) for the 103 pilot dialogues, the 60-request CLINC150 comparison and the separate 215-dialogue development sample. |
| How can I start from the original dialogues? | [Optional acquisition protocol](reproduction/development/protocol.md) for the development split, including model, runtime and input checksums. |

The replay checks finite computations. The paper gives the asymptotic proofs. The repository contains no raw conversations, model weights, runtime binaries or font files.

## Citation

If you use the code or results in your research, please cite [the paper](https://tianmuliangfeng.github.io/papers/limited-lookahead/). GitHub also provides this citation through [CITATION.cff](CITATION.cff).

```bibtex
@misc{zeng2026lookahead,
  author = {Zeng, Sixian},
  title = {{The Cost of Limited Lookahead in Probability-Constrained Candidate Generation}},
  year = {2026},
  note = {Manuscript},
  url = {https://tianmuliangfeng.github.io/papers/limited-lookahead/}
}
```

## License

The original code and accompanying documentation are available under the [MIT License](LICENSE). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) covers the author's rights in the original experimental data. Third-party materials retain their own terms. See [data attribution and third-party notices](reproduction/empirical/README.md#data-attribution-and-third-party-notices).
