import json

d = json.load(open("/opt/dsv100-models/base/config.json"))
print("top keys:", sorted(d.keys()))
t = d.get("text_config", d)
if isinstance(t, dict):
    print("text keys:", sorted(t.keys())[:30])
    for k in (
        "num_hidden_layers",
        "hidden_size",
        "num_attention_heads",
        "kv_source_layer_ids",
        "sliding_window",
        "model_type",
    ):
        if k in t:
            print(f"{k} = {t[k]}")
