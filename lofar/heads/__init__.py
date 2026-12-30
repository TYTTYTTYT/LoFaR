"""Head analysis: which attention heads are streaming heads and which are retrieval heads (DuoAttention, Xiao et al. 2025), how far each
head looks (attention mass per region of keys), and where the attention of a retrieving query goes with and without its needle.
Separate from the inference engine:
  model.py                a differentiable Qwen3 / Llama forward (torch + FlexAttention) on the engine's weight loader
  duo.py, duo_data.py     DuoAttention head identification ported to that forward
  mass.py                 per-head attention mass within a distance and on the sinks, from FlexAttention log-sum-exps; the sink mass
                          per query
  needle.py               the passkey prompt with and without its needle: per-head attention of the retrieving query
Results go to $LOFAR_OUT/heads/<model>/; the command line is tools/heads.py; docs/HEADS.md has the protocols."""
