"""Pinned Okayama global Q1 comprehension experiment; no text correction."""
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REVISION = "8cbf7ff03043fc8c0256f1bc789987eaea14c87e"
DATA = ROOT / "dataset/japanese/jp-univ-essay" / REVISION
RAW = DATA / "raw/essay_texts.jsonl"
RAW_SHA256 = "cc29d0144c0e285ec7b6b62582d0cff76d4a4c474d1884b9b80ca4bf9e876634"
MANIFEST = ROOT / "jp_global1_split.json"
RUBRIC = ROOT / "rubrics/jp_global1_comprehensiveness.txt"
SEED = 1
QUOTAS = {1: 0, 2: 30, 3: 51, 4: 17, 5: 2}
QUESTION = "グローバリゼーションは、世界、または各国の所得格差をどのように変化させましたか。また、なぜ所得格差拡大、または縮小の現象が現れたと考えますか。300字以内で答えなさい。"

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read_rows():
    if sha(RAW) != RAW_SHA256:
        raise ValueError("Japanese source SHA256 mismatch")
    source = json.loads(RAW.read_text(encoding="utf-8"))
    rows, students, texts = {}, set(), set()
    for item in source:
        if item["theme"] != "global" or item["question"] != 1:
            continue
        sid, text, score = str(item["student_id"]), item["answer"], item["comprehensiveness"]
        eid = "global-q1-" + sid
        normalized = " ".join(text.split()) if isinstance(text,str) else ""
        if (not sid or sid in students or eid in rows or not normalized or normalized == "nan"
                or normalized in texts or type(score) is not int or score not in range(1,6)):
            raise ValueError("Invalid/duplicate Japanese record")
        students.add(sid); texts.add(normalized)
        rows[eid] = dict(essay_id=eid, student_id=sid, essay_prompt=QUESTION,
                         response=text, answer=score)
    if len(rows) != 328 or Counter(r["answer"] for r in rows.values()) != Counter({2:100,3:167,4:57,5:4}):
        raise ValueError("Japanese population differs from verified 328 essays")
    return rows

def manifest_data():
    rows = read_rows(); rng = random.Random(SEED); train=[]
    for score, quota in QUOTAS.items():
        train.extend(rng.sample(sorted(k for k,v in rows.items() if v["answer"]==score),quota))
    rng.shuffle(train)
    selected=set(train); test=sorted(set(rows)-selected)
    return dict(dataset="JP_GLOBAL1", source="https://huggingface.co/datasets/cl-okayama/jp-univ-essay",
        revision=REVISION,
        rubric_source=dict(file="GSK2021-B_manual_v1.02.pdf", figure=3, pdf_page=4,
            sha256=sha(DATA/"references/GSK2021-B_manual_v1.02.pdf"), transcription="Comprehension row only; visual verification; line wraps removed."),
        question_source=dict(file="Takeuchi_2021_IPSJ-JNL6209021.pdf", table="A.1", pdf_page=17,
            sha256=sha(DATA/"references/Takeuchi_2021_IPSJ-JNL6209021.pdf")), source_file=RAW.relative_to(ROOT).as_posix(), source_sha256=RAW_SHA256,
        theme="global", question=1, trait="comprehensiveness", score_range=[1,5], seed=SEED,
        train_quotas={str(k):v for k,v in QUOTAS.items()}, train_ids=train, test_ids=test,
        train_count=100, test_count=228, validation_count=0, rubric_sha256=sha(RUBRIC),
        protocol="Sorted IDs; Python random.Random(1); sample without replacement per score; shuffle training once; sorted remainder as test.",
        license="Pinned Hugging Face README: CC BY 4.0. Attribution retained. No blanket privacy clearance implied.",
        limitation="Lecture/reference document unavailable; original question, Figure 3 comprehension rubric and uncorrected essay only. Not full human-rating environment.")

def prepare_dataset():
    rows=read_rows(); config=json.loads(MANIFEST.read_text(encoding="utf-8"))
    # Recompute the full deterministic partition, not merely its row counts.
    if config != manifest_data():
        raise ValueError("Japanese split/Rubric/config differs from pinned protocol")
    train=[rows[k] for k in config["train_ids"]]; test=[rows[k] for k in config["test_ids"]]
    for key in (lambda r:r["essay_id"], lambda r:r["student_id"], lambda r:" ".join(r["response"].split())):
        if not {key(r) for r in train}.isdisjoint(key(r) for r in test):
            raise ValueError("Japanese train/test leakage")
    return train, [], test

def privacy_scan():
    patterns={"email":r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}",
              "phone":r"(?<![0-9])0[0-9]{1,4}[-ー][0-9]{1,4}[-ー][0-9]{3,4}(?![0-9])",
              "postal":r"〒?\d{3}[-ー]\d{4}",
              "address":r"(?:東京都|北海道|大阪府|京都府|.{2,3}県).{1,15}[市区町村].{0,20}[0-9０-９]+(?:丁目|番地|番|号)",
              "identity_claim":r"(?:私の名前|氏名|学籍番号|学生番号|住所|電話番号)"}
    return {name:[k for k,v in read_rows().items() if re.search(pattern,v["response"])]
            for name,pattern in patterns.items()}

if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--create-split",action="store_true")
    args=parser.parse_args()
    if args.create_split:
        with MANIFEST.open("x",encoding="utf-8") as f:json.dump(manifest_data(),f,ensure_ascii=False,indent=2);f.write("\n")
    train,_,test=prepare_dataset()
    print(json.dumps(dict(train=len(train),test=len(test),train_distribution=dict(Counter(r["answer"] for r in train)),
        test_distribution=dict(Counter(r["answer"] for r in test)),intersections=dict(student=0,essay=0,text=0),
        privacy_flags=privacy_scan(),source_sha256=sha(RAW),split_sha256=sha(MANIFEST)),ensure_ascii=False,indent=2))


def metrics(responses, essays):
    if len(responses) != len(essays):
        raise ValueError("Metrics require one response per essay")
    import reliability
    pairs=[(r["answer"], reliability.parse_venus_score(s,(1,5))[0]) for s,r in zip(responses,essays)]
    valid=[(a,b) for a,b in pairs if b is not None]
    return dict(valid_n=len(valid), total_n=len(essays), mae=sum(abs(a-b) for a,b in valid)/len(valid) if valid else None)

def save_round_summary(directory, number, current_rubric, best_rubric, best_qwk, current_qwk):
    import reliability, checkpoint
    path=Path(directory)/"metrics.jsonl"
    rows=[json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
    candidates=[r for r in rows if r["rubric_sha256"] == reliability.rubric_version(current_rubric) and r["qwk"] == current_qwk]
    row=candidates[-1]
    summary=dict(round=number, current_best_qwk=row["qwk"], current_best_mae=row["mae"],
        best_so_far_qwk=best_qwk, current_rubric_sha256=reliability.rubric_version(current_rubric),
        best_so_far_rubric_sha256=reliability.rubric_version(best_rubric), valid_n=row["valid_n"])
    checkpoint.atomic_write(Path(directory)/"metrics.json",json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False))
