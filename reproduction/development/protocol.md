# Hotel development protocol

The article uses all qualifying dialogues in the two official [MultiWOZ 2.2 development shards](https://github.com/budzianowski/multiwoz/tree/master/data/MultiWOZ_2.2/dev). Save the original bytes for dialogues_001.json and dialogues_002.json as dev1.json and dev2.json under a local directory called raw. The acquisition script checks both hashes. The remaining MultiWOZ test shard is outside this study.

## Cohort and order

For each dialogue stop at the first user turn with active hotel intent find_hotel and at least two concrete fields among type, price range and area. Use any for missing or unrestricted values. Stop and drop a dialogue if a relevant field is outside the schema or multivalued during this scan. Sort by the SHA-256 of the dialogue identifier. The ordered eligibility digest covers identifiers, turn numbers, target indices and both exact and normalized prompt hashes. All digests use SHA-256.

| Input | Digest |
| --- | --- |
| dev1.json | e7ddb563e4da5766ea820cc826dead77e7ca219c19b761e218d62d9c999a252e |
| dev2.json | ede6a2c17fd6c5846214b8cabc1ef8f7cc8be01cfbacaa162bcafec9e87724e9 |
| 215 ordered entries | e8475aad6fc6fd9a1c499cf2d9a11e044bb0ddacb75853e978c8517c8a4433cf |
| llama.dll | aacb073c9c0d30090dd3e56f49772545452ccc4fd311efbfdb7d1bba7bbb0bda |
| GGUF checkpoint | d7efb072e7724d25048a4fda0a3e10b04bdef5d06b1403a1c93bd9f1240a63c8 |

An ordered total of 115 plus 100 dialogues qualifies. Field order is a within-dialogue condition. The pilot uses 103 separate test dialogues. The two panels use the same checkpoint, grammar, rank rule and p of 0.90. For each contrast average the two orders first, then average dialogues. Repeat with 10,000 paired resamples of dialogues, using NumPy PCG64 seeded at 20261219. Retain all eligible rows. Inspect the signed differences and recompute each mean without the largest absolute paired contribution.

## Optional acquisition

Use Python 3.12 with NumPy 2.3.5 on Windows x64. Place the [llama.cpp b11669](https://github.com/ggml-org/llama.cpp/releases/tag/b11669) CPU runtime in a directory named runtime, together with its required libraries. Use the [Qwen2.5-1.5B-Instruct Q8_0 GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/main/qwen2.5-1.5b-instruct-q8_0.gguf) as model.gguf. The Python bridge is specific to the recorded ABI. Use the existing distributions for portable replay on other systems. Model scoring can vary with hardware or batching.

```sh
python -B acquire.py --bin runtime --model model.gguf --data raw --out new-edges.json
```

Run from this directory using a fresh output filename. The acquisition program also rescans leaves 0, 35 and 71 for both field orders on rows 0, 107 and 214 without shared prefix evaluation. The supplied distributions used the batched run. The JSON created locally carries a hash of this protocol file in its metadata. This public description was condensed after acquisition, so its documentation digest differs from the original record. It does not affect scores or selection.

Follow [the replay guide](../empirical/README.md) to prepare anonymized laws and recompute the measurements. When working from its directory pass `../development/new-edges.json` and `--data ../development/raw` to the preparation script. Keep raw text and runtime files out of any redistributed result.
