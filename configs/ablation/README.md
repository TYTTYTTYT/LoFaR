# Settings of the ablation experiments

One file per model (`qwen3-8b.json`, `llama3-8b-instruct.json`). Every entry is one run setting:

    "<name>": {"method": "lofar" | "rerope", "options": {...}, "tag": "<folder name of its results>"}

`options` of a `lofar` entry is the complete recipe (`L_c`, `cf`, `logn_c`, `pivot_delta` and the variant's own keys), so nothing
is taken from the model's default recipe; `options` of a `rerope` entry are ReRoPE's options (`lofar/methods/options.py`). `tag` is
what the method writes for these options; `python analysis/ablation_tables.py --check` compares the two.

## `validation`: the ablation and the calibration table

Run on the small validation set by `tools/tune.py run` (`scripts/reproduce_ablations.sh --only ablation,calib`).

| Entry | Setting |
|---|---|
| `lofar` | LoFaR at the model's setting |
| `far_full` | the far keys keep every plane: high- and mid-frequency planes at the true distance, low-frequency planes at `L_c` |
| `far_pin_all` | the far keys keep every plane, all of them at `L_c` (ReRoPE's far field with LoFaR's sinks and calibration) |
| `none` | no calibration (`logn_c` 0) |
| `sink_c1`, `_c2`, `_c3` | the far field scaled around the sink level, c = 1, 2, 3, offset 0 |
| `zero_far_c1`, `_c2`, `_c3` | the far field scaled around zero (`pivot_ref` `"zero"`) |
| `zero_row_c1`, `_c2`, `_c3` | the whole row scaled around zero (`pivot_ref` `"zero"`, `logn_scope` `"all"`) |
| `rerope` | ReRoPE at its setting for the model |
| `rerope_fdrop` | the same without the high- and mid-frequency planes of its far keys (`rerope_fdrop`: the first plane kept) |

## `slowpos`: the far low-frequency planes at another distance

Run by `tools/band_pin.py` (`scripts/reproduce_ablations.sh --only slowpos`): `reference` (at `L_c`), `random` (`far_rand`: each far
key at its own distance between `L_c` and this value, half the period of plane `cf`), `half` (`far_lag` `L_c / 2`), `query`
(`far_lag` 0), `ahead` (`far_lag` `-L_c`). Qwen3-8B runs this experiment at `L_c` 8192, `cf` 38, c = 3, which is not its setting
in the other tables.
