# Rounds of the hyperparameter search

One file per search, `<model>/<method>.json`: the rounds of the validation search of that method on that model, in the order they
run (`scripts/reproduce_tuning.sh`, `tools/tune.py rounds`; [docs/TUNING.md](../../docs/TUNING.md) describes the procedure). A
(model, method) pair without a file has no search: its setting is a published one, the default, or follows from the target length.

    {"model": "<registry name>", "method": "lofar" | "selfextend" | "dpe" | "jetlong" | "rerope" | "dca",
     ["ruler": {options},]
     "rounds": [{"name": "...", "stage": "...", "set": "small" | "whole", "candidates": {"<tag>": {options}, ...}}, ...]}

- `set`: `small` is the 270-prompt subset of the validation set (`data/tuning/val_mini.json`), `whole` all 900 prompts.
- `stage`: rounds of one stage are ranked together. LoFaR has two stages, `geometry` (`L_c` and `cf` at a fixed calibration) and
  `calibration` (`logn_c` and `pivot_delta` at the chosen geometry); a baseline has one, `search`. The setting of a search is the
  first place of the whole-set rounds of its last stage, or of its small-set rounds when the stage has no whole-set round.
- `candidates`: the settings scored in this round. The key is the tag of the setting, the name of its results folder, and the
  value the options that give this tag: for `lofar` the complete recipe (`L_c`, `cf`, `logn_c`, `pivot_delta`), so that nothing is
  taken from the model's default recipe, for a baseline its options (`lofar/methods/options.py`). Before any run,
  `tools/tune.py rounds` checks every tag against the options.
- `ruler` (optional) holds more options of the RULER benchmark (`lofar/eval/benchmarks/ruler.py`) for the runs of the file;
  `{"chat": true}` sends the prompts in the model's chat template.
- `dpe_dims` (DPE only) is the file of the model's key-dimension statistics, relative to `$LOFAR_DATA`; `tools/dpe_dims.py` writes it.
- `note` (optional) is printed with the round. "reconstructed from the result folders" marks a round whose list is the set of
  settings that have results on that set.

A setting may appear in several rounds: the centre of a calibration search is scored in the geometry stage and listed again, and
every setting of a whole-set round is scored on the small set in an earlier round. Its finished prompts are not run again.
