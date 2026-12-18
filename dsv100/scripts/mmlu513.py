#!/usr/bin/env python3
"""Score this deployment on the exact 513 MMLU items another build published.

The comparison is only honest if the questions are the same bytes. The other
build pins the dataset revision, the 9-per-subject draw and the prompt template,
and prints a sha256 for every prompt. This rebuilds the items from that same
revision, refuses to score unless every sha256 matches, then asks the served
model and grades it with the same regex the other build used.

Usage: mmlu513.py [port] [out.json]
"""
import json
import os
import random
import re
import sys
import time
import urllib.request

PORT = sys.argv[1] if len(sys.argv) > 1 else "18042"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/opt/dsv100-eval/mmlu513.json"
BASE = "http://127.0.0.1:%s" % PORT
DATA = "/opt/dsv100-eval/data/mmlu"
SEED = 20261110
REV = "c30699e8356da336a370243923dbaf21066bb9fe"
PER_SUBJECT = 9
LETTERS = "ABCD"
MC_INSTRUCTION = ("The following is a multiple choice question about {subject}. Reply with the line "
                  "\"Answer: X\", where X is the letter of the correct option, and nothing else.\n\n")
MC_ANSWER = re.compile(r"Answer\s*:\s*\**\s*\(?\s*([ABCD])(?![A-Za-z])")

SUBJECTS = [
    "abstract_algebra", "anatomy", "astronomy", "business_ethics",
    "clinical_knowledge", "college_biology", "college_chemistry",
    "college_computer_science", "college_mathematics", "college_medicine",
    "college_physics", "computer_security", "conceptual_physics",
    "econometrics", "electrical_engineering", "elementary_mathematics",
    "formal_logic", "global_facts", "high_school_biology",
    "high_school_chemistry", "high_school_computer_science",
    "high_school_european_history", "high_school_geography",
    "high_school_government_and_politics", "high_school_macroeconomics",
    "high_school_mathematics", "high_school_microeconomics",
    "high_school_physics", "high_school_psychology", "high_school_statistics",
    "high_school_us_history", "high_school_world_history", "human_aging",
    "human_sexuality", "international_law", "jurisprudence",
    "logical_fallacies", "machine_learning", "management", "marketing",
    "medical_genetics", "miscellaneous", "moral_disputes", "moral_scenarios",
    "nutrition", "philosophy", "prehistory", "professional_accounting",
    "professional_law", "professional_medicine", "professional_psychology",
    "public_relations", "security_studies", "sociology", "us_foreign_policy",
    "virology", "world_religions",
]


def get(url, timeout=300):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def fetch_mmlu():
    """Read the pinned revision's test split, one parquet per subject.

    The repo ships per-subject parquet, so the whole split is 57 small files
    rather than one 47 MB blob. Row order inside a file is the dataset's own
    order, which is what the published item ids index into.
    """
    import pyarrow.parquet as pq

    os.makedirs(DATA, exist_ok=True)
    base = "https://huggingface.co/datasets/cais/mmlu/resolve/%s" % REV
    out = {}
    for subject in sorted(SUBJECTS):
        path = os.path.join(DATA, "test-%s.parquet" % subject)
        if not os.path.exists(path):
            url = "%s/%s/test-00000-of-00001.parquet" % (base, subject)
            raw = get(url)
            with open(path, "wb") as fh:
                fh.write(raw)
        out[subject] = pq.read_table(path).to_pylist()
    return out


def mc_message(subject, question, choices):
    if len(choices) != 4:
        raise ValueError("an MMLU item has 4 choices, got %d" % len(choices))
    body = question.strip() + "\n" + "\n".join(
        "%s. %s" % (LETTERS[i], str(c).strip()) for i, c in enumerate(choices))
    return MC_INSTRUCTION.format(subject=subject.replace("_", " ")) + body


def build_items(by_subject, pinned):
    """Rebuild the draw and verify it against the published sha256 per prompt."""
    items, bad = [], 0
    for subject in sorted(by_subject):
        rows = by_subject[subject]
        for i in sorted(random.Random("%d:mmlu:%s" % (SEED, subject))
                        .sample(range(len(rows)), PER_SUBJECT)):
            row = rows[i]
            prompt = mc_message(subject, row["question"], row["choices"])
            ident = "mmlu-%s-%04d" % (subject, i)
            want = pinned.get(ident)
            if want is None:
                raise SystemExit("plan has no item %s" % ident)
            got = __import__("hashlib").sha256(prompt.encode()).hexdigest()
            if got != want:
                bad += 1
                continue
            items.append({"id": ident, "subject": subject,
                          "prompt": prompt, "gold": int(row["answer"])})
    return items, bad


def ask(prompt):
    body = json.dumps({
        "model": "deepseek-v4.1-flash",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 8,
        "chat_template_kwargs": {"thinking": False},
    }).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        ev = json.loads(r.read())
    return ev["choices"][0]["message"].get("content") or ""


def main():
    plan = json.loads(open("/opt/dsv100-eval/plan-v1.ids.json", encoding="utf-8").read())
    pinned = {m["id"]: m["prompt_sha256"] for m in plan["mc"]}
    print("plan: %d mc items, dataset rev %s" % (len(plan["mc"]), REV), flush=True)
    by_subject = fetch_mmlu()
    items, bad = build_items(by_subject, pinned)
    print("rebuilt %d items, %d sha256 mismatch" % (len(items), bad), flush=True)
    if bad or len(items) != len(plan["mc"]):
        raise SystemExit("item rebuild does not match the published plan: refusing to score")

    done, correct, missing = [], 0, 0
    t0 = time.perf_counter()
    for n, it in enumerate(items, 1):
        text = ask(it["prompt"])
        m = MC_ANSWER.search(text)
        got = LETTERS.index(m.group(1)) if m else None
        ok = got == it["gold"]
        correct += ok
        missing += got is None
        done.append({"id": it["id"], "gold": it["gold"], "got": got, "ok": ok})
        if n % 25 == 0 or n == len(items):
            el = time.perf_counter() - t0
            print("%4d/%d  acc=%.4f  no-answer=%d  %.1fs  eta %.0fs"
                  % (n, len(items), correct / n, missing, el,
                     el / n * (len(items) - n)), flush=True)

    acc = correct / len(items)
    se = (acc * (1 - acc) / len(items)) ** 0.5
    rec = {"model": "deepseek-v4.1-flash", "items": len(items), "correct": correct,
           "accuracy": acc, "stderr": se, "no_answer": missing,
           "dataset_rev": REV, "plan_sha256": plan["plan_sha256"], "per_item": done}
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1)
    print("\nMMLU 513: %.4f (+-%.4f), no-answer %d, saved %s" % (acc, se, missing, OUT))


main()
