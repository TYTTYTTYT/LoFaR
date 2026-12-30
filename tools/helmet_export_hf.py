"""Export the Hugging Face datasets that HELMET's data.py loads by name, with datasets 3.x, so that the datasets 5 of the main
environment reads the same rows (datasets >= 4 refuses loading scripts, which trec, banking77, nlu_evaluation_data and multi_lexsum
still use).

Run with a Python that has datasets 3.x first on its path (the script imports neither torch nor lofar), as scripts/helmet_prep.sh does:
    pip install --target <dir> "datasets==3.6.0" "huggingface_hub==0.30.2"
    PYTHONPATH=<dir> python tools/helmet_export_hf.py [--out DIR]       (default: $LOFAR_DATA/helmet/hf)
Each dataset is saved whole (every split) with save_to_disk under <out>/<name>; lofar/eval/helmet.py (HF_LOCAL) maps HELMET's
load_dataset(path, name) calls onto these copies with load_from_disk, rows and order unchanged.  The calls below are data.py's own
(HELMET aeadacc), arguments included: InfiniteBench with its Features.

nlu_evaluation_data: the Hub copy HELMET names (xingkunliuxtracta/nlu_evaluation_data) is not available.  build_nlu() makes
the same dataset the original loading script made (huggingface/datasets 2.0.0, datasets/nlu_evaluation_data, version 1.1.0; no remote
code is run, its steps are written out here): the GitHub CSV of xliuhw/NLU-Evaluation-Data, rows in file order, rows whose
answer_annotation is "null" dropped (25,715 kept), text = answer_annotation without its "[entity : words]" marks, label =
scenario_intent as a ClassLabel over the 68 names below.  HELMET's train_test_split(test_size=0.1, seed) then sees the same rows."""
import argparse
import csv
import os
import re
import urllib.request

from datasets import ClassLabel, Dataset, DatasetDict, Features, Sequence, Value, load_dataset

INFBENCH_FT = Features({"id": Value("int64"), "context": Value("string"), "input": Value("string"), "answer": Sequence(Value("string")),
                        "options": Sequence(Value("string"))})
NLU_CSV = "https://raw.githubusercontent.com/xliuhw/NLU-Evaluation-Data/master/AnnotatedData/NLU-Data-Home-Domain-Annotated-All.csv"
NLU_LABELS = [   # the ClassLabel names of the original script, in its order (label ids follow it)
    'alarm_query', 'alarm_remove', 'alarm_set', 'audio_volume_down', 'audio_volume_mute', 'audio_volume_other', 'audio_volume_up', 'calendar_query',
    'calendar_remove', 'calendar_set', 'cooking_query', 'cooking_recipe', 'datetime_convert', 'datetime_query', 'email_addcontact', 'email_query',
    'email_querycontact', 'email_sendemail', 'general_affirm', 'general_commandstop', 'general_confirm', 'general_dontcare', 'general_explain', 'general_greet',
    'general_joke', 'general_negate', 'general_praise', 'general_quirky', 'general_repeat', 'iot_cleaning', 'iot_coffee', 'iot_hue_lightchange',
    'iot_hue_lightdim', 'iot_hue_lightoff', 'iot_hue_lighton', 'iot_hue_lightup', 'iot_wemo_off', 'iot_wemo_on', 'lists_createoradd', 'lists_query',
    'lists_remove', 'music_dislikeness', 'music_likeness', 'music_query', 'music_settings', 'news_query', 'play_audiobook', 'play_game',
    'play_music', 'play_podcasts', 'play_radio', 'qa_currency', 'qa_definition', 'qa_factoid', 'qa_maths', 'qa_stock',
    'recommendation_events', 'recommendation_locations', 'recommendation_movies', 'social_post', 'social_query', 'takeaway_order', 'takeaway_query', 'transport_query',
    'transport_taxi', 'transport_ticket', 'transport_traffic', 'weather_query',
]


def build_nlu(src):
    """The rows of the original script's _generate_examples, from the downloaded CSV `src`."""
    pat = re.compile(r"\[(.+?)\s+\:+\s(.+?)\]")
    rows = dict(text=[], scenario=[], label=[])
    with open(src, encoding="utf-8") as f:
        r = csv.reader(f, quotechar='"', delimiter=";", quoting=csv.QUOTE_ALL, skipinitialspace=True)
        next(r)
        for (userid, answerid, scenario, intent, status, answer_annotation, notes, suggested_entities, answer_normalised, answer,
             question) in r:
            if answer_annotation == "null":
                continue
            rows["text"].append(pat.sub(r"\2", answer_annotation))
            rows["scenario"].append(scenario)
            rows["label"].append(f"{scenario}_{intent}")
    ft = Features({"text": Value("string"), "scenario": Value("string"), "label": ClassLabel(names=NLU_LABELS)})
    rows["label"] = [ft["label"].str2int(x) for x in rows["label"]]
    return DatasetDict(train=Dataset.from_dict(rows, features=ft))


CALLS = {   # name under <out>: (args, kwargs) of data.py's load_dataset call
    "narrativeqa": (("narrativeqa",), {}),
    "multi_lexsum_v20230518": (("allenai/multi_lexsum",), dict(name="v20230518", trust_remote_code=True)),
    "trec": (("CogComp/trec",), dict(trust_remote_code=True)),
    "banking77": (("PolyAI/banking77",), dict(trust_remote_code=True)),
    "clinc_oos_plus": (("clinc/clinc_oos", "plus"), {}),
    "nlu_evaluation_data": None,   # build_nlu
    "infinitebench": (("xinrongzhang2022/infinitebench",), dict(features=INFBENCH_FT)),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--out", default=os.path.join(os.environ.get("LOFAR_DATA", os.path.join(os.environ.get("LOFAR_WORK", repo), "lofar_data")), "helmet", "hf"))
    ap.add_argument("--only", default="", help="comma-separated names of CALLS")
    a = ap.parse_args()
    for name in CALLS:
        args, kw = CALLS[name] or ((), {})
        if a.only and name not in a.only.split(","):
            continue
        dst = os.path.join(a.out, name)
        if os.path.exists(os.path.join(dst, "dataset_dict.json")):
            print(f"{name}: exists", flush=True)
            continue
        if CALLS[name] is None:
            src = os.path.join(a.out, "_src", "NLU-Data-Home-Domain-Annotated-All.csv")
            os.makedirs(os.path.dirname(src), exist_ok=True)
            if not os.path.exists(src):
                urllib.request.urlretrieve(NLU_CSV, src)
            d = build_nlu(src)
        else:
            d = load_dataset(*args, **kw)
        d.save_to_disk(dst)
        print(f"{name}: {', '.join(f'{s} {len(x)}' for s, x in d.items())} -> {dst}", flush=True)
