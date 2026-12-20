# Offline replay of structured candidate sets

The supplied inputs are rational reference distributions on finite legal trees. No raw dialogue, request text, model weights, or credentials are included. The calculations use CPU only, with no service calls. Model acquisition and the checks performed on a realized set are distinct steps.

## Running the replay

Run from this directory with Python 3.10 or newer, NumPy and assertions enabled. The pilot reference environment used Python 3.10.11 and NumPy 2.2.6. Use an empty output directory to keep previous runs separate.

```sh
python -B replay.py --out pilot-results
python -B paired.py pilot-results
```

To check sensitivity to the arithmetic used after model scoring, run `python -B prepare.py hotel_branches.json.gz --out pilot-recheck`. This recalculates the rational input from anonymized branching scores, checks the 54 separate-path entries and repeats all Path, Roll 1 and full-information per-seed decisions with 80-digit decimal exponentials. The order-preserving anonymization drops the text, ID and prompt hash. For different platforms a new working directory avoids overwriting the supplied reference if binary64 exponentials differ in the last bit. For an optional development recheck use `python -B prepare.py dev_branches.json.gz --dev --out dev-recheck`.

For the separate hotel development sample use these commands with the prepared development inputs.

```sh
python -B replay.py --dev --out development-results
python -B paired.py development-results --dev
```

To convert a new development acquisition from the sibling development directory, point `--data` at the folder containing `dev1.json` and `dev2.json`. The following example assumes the scored file is named `new-edges.json`. The conversion verifies the ordered eligibility list and gold indices, the checkpoint, both token tries, and 18 separate-path checks at rows 0, 107 and 214. Optionally pass the original pilot input as `--pilot PATH` to check disjoint identifiers and prompt hashes.

```sh
python -B prepare.py ../development/new-edges.json --dev --data ../development/raw --out fresh-laws
python -B replay.py --dev --data fresh-laws --out fresh-results
python -B paired.py fresh-results --dev
```

## Inputs and units

* The hotel files `hotel_type_first.json.gz` and `hotel_area_first.json.gz` use the same 103 pilot dialogues. Their row order is fixed by sorting the SHA-256 hashes of dialogue IDs. Corresponding rows always refer to the same request. The development files use the `dev_` prefix and a separate order. Never pool these samples. The first sample uses [MultiWOZ 2.2 test shard 001](https://github.com/budzianowski/multiwoz/blob/master/data/MultiWOZ_2.2/test/dialogues_001.json), file SHA-256 `d6f43876cf130fdb2dfa8f96bc056b0995354137f02122e004925d01264ed386`. Contracting forced token edges leaves 16 type-first or 31 area-first forks. The input prompt, selection and value ordering are given in the paper and in `prepare.py`. The common checkpoint digest is `d7efb072e7724d25048a4fda0a3e10b04bdef5d06b1403a1c93bd9f1240a63c8`, matching the [Qwen2.5-1.5B-Instruct Q8_0 GGUF file](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/main/qwen2.5-1.5b-instruct-q8_0.gguf).
* The 60 rows of `mask_trie.json.gz` use one test item per intent from the first four domains of [CLINC150](https://github.com/clinc/oos-eval/tree/828f8093932c8fe6ca7936c3d2e52903b1c523de/data). These rows supply the adverse comparison of the two policies using only current information. They do not enter hotel aggregates.
* Each compressed JSON document contains `paths` in canonical leaf order and `rows` in request order. Each row stores a zero-based target index and the list of positive leaf probabilities as integer numerator and denominator pairs. The target enters only evaluation. Descendant sums reconstruct the original local mask law exactly, including token ties resolved by minimum descendant index. Rational input avoids exponentiation discrepancies between math libraries. The associated `*_direct.json` contains the 54 absolute pilot or development branching-score discrepancies in nats from independent teacher-forced paths. These are separate from the distributions used for replay.
* The inventory histogram in `replay.py` counts distinct database rows grouped by hotel type, price and area. It comes from [the MultiWOZ inventory](https://raw.githubusercontent.com/budzianowski/multiwoz/master/db/hotel_db.json), SHA-256 `7f7d0fa564f6735b6a168a3ab72c7ca6f1180c49fa8a285bd9ebf7dac10e5e45`. Expanding a group into distinct row indices preserves all counts, unions and intersections for these queries. Indices within that expansion need not match the source order. The verifier tests each concrete constraint and accepts any value for an unrestricted field. Empty results are legal.
* The frozen `timers.csv` contains every measured pilot repetition for the two reported policies, including execution position and block. These are durations in nanoseconds. The replay recomputes the sums of within-request medians in milliseconds from these observations. It does not remeasure historical timings. The validation loop tests canonical JSON, schema constraints and explicit price or area conflicts, independently of the separate inventory analysis.

## Data attribution and third-party notices

Sixian Zeng grants [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for the original measurements and compilations in the [ten replay inputs](../../SHA256SUMS.txt), limited to the rights the author can grant. These contributions include timings, computed scores, probability trees and numerical comparisons. When sharing them, credit Sixian Zeng, link to [this repository](https://github.com/tianmuliangfeng/limited-lookahead) and the license, and indicate any changes.

Third-party rights in the underlying data, annotations and software remain with their respective holders.

* **MultiWOZ.** The hotel inputs use [MultiWOZ 2.2](https://aclanthology.org/2020.nlp4convai-1.13/) by Zang et al. (2020). We mapped dialogue annotations to target indices and aggregated the hotel inventory by type, price and area. The [source repository](https://github.com/budzianowski/multiwoz/blob/master/LICENSE) carries the MIT notice, Copyright (c) 2019 Paweł Budzianowski.
* **CLINC150.** The intent panel uses [An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction](https://aclanthology.org/D19-1131/) by Larson et al. (2019), distributed under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) at the [revision used here](https://github.com/clinc/oos-eval/blob/828f8093932c8fe6ca7936c3d2e52903b1c523de/LICENSE). We selected 60 requests, encoded labels as indices and stored the model probabilities without the request text.
* **Model and runtime.** Scoring used [Qwen2.5-1.5B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/main/LICENSE) (Apache-2.0) and [llama.cpp b11669](https://github.com/ggml-org/llama.cpp/blob/b11669/LICENSE) (MIT, Copyright (c) 2023-2026 The ggml authors). The Python bridge follows that release's C interface.

The [MIT permission and warranty terms](../../LICENSE) also accompany the two upstream MIT copyright notices above.

## Outputs and checks

For each request the CSV contains the following families of fields.

| Fields | Meaning |
| --- | --- |
| `row`, `gold` | Zero-based paired row and target leaf indices |
| `path`, `roll`, `compact` | Per-seed terminal counts with zero, one or full extra observation depth. Compact gives the per-seed minimum. |
| `*_mask`, `*_reads` | Hexadecimal set of retained leaf IDs and distinct fork distributions retrieved by a policy for that request |
| `*_records`, `*_match` | Distinct returned records and their intersection mask with the annotated query, for hotels only |
| `scheduled1`, `myopic1`, `scheduled2`, `myopic2` | Expected count for one pruning at the stated order, integrated over the seed |
| `violation`, `excess_pp`, `large_violation` | Whether sharing a first-order pruning violates the pair cap, maximum positive diagonal excess in percentage points, and whether this exceeds 0.01 percentage points |
| `fresh`, `shared`, `cmp` | Expected distinct checks for the two-proposal service under the joint cap. Sign of Shared minus Fresh is taken in exact arithmetic. |
| `fresh_hit_pp`, `shared_hit_pp`, `delta_hit_pp` | Probability in percent of at least one exact match and the change in percentage points |
| `M1`, `F1`, `M2`, `F2` | Midpoint of a certified optimum bracket under each moment constraint. F additionally fixes the distribution of the first Scheduled action. |
| `M_width1`, `F_width1` and second-order analogues | Widths in candidates, conditional on the frozen input |

The primary arithmetic uses a rational threshold of 9/10. `policy.py` checks retained masks against the prefix and per-seed conditions. A separate count-indexed optimization verifies the full per-seed optimum. `mixture.py` and `continuation.py` use numerical proposals followed by outward bounds. Comparisons on a different linear algebra library should use the certificates as well as displayed precision. Concentration tests for reuse use exact integrated moments in `replay.py` with no Monte Carlo sampling.

The paired script takes a dialogue mean over the two field orders before computing effects. It uses 10,000 paired percentile replicates with NumPy PCG64 seeded at 20261219. One index matrix is shared across all reported metrics. Percentiles use linear interpolation. Influence drops one dialogue with the largest absolute difference in the relevant comparison, breaking ties by row order. Pointwise bootstrap intervals describe variation across the observed dialogues. They cannot certify feasibility or measure uncertainty in a frozen probability estimate.
