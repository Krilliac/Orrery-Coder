"""Retrieve attributed examples from a local training split for optional few-shot prompting."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import tempfile

STOP = set("a an the that this it to of on for in is are and or be should would only must as your you write code function named called implement python given input output return returns without use using complete signature standard example examples task following from if by with its all can please".split())
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def terms(value):
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", value)
    return tuple(dict.fromkeys(w for w in TOKEN.findall(text.lower()) if 1 < len(w) < 48 and w not in STOP and not w.isdecimal()))


def canonical(value):
    return " ".join(value.lower().split())


def build_index(source: Path, output: Path):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        tmp = Path(scratch) / "examples.sqlite"
        db = sqlite3.connect(tmp)
        try:
            db.executescript("""
                CREATE TABLE examples(id INTEGER PRIMARY KEY, prompt TEXT, response TEXT, source TEXT);
                CREATE VIRTUAL TABLE search USING fts5(words);
                CREATE VIRTUAL TABLE vocabulary USING fts5vocab(search, 'row');
                CREATE TABLE metadata(name TEXT PRIMARY KEY, value TEXT);
            """)
            count = 0
            with source.open("rb") as f:
                for raw in f:
                    sha.update(raw)
                    if not raw.strip():
                        continue
                    row = json.loads(raw)
                    prompt, answer = row.get("prompt"), row.get("response")
                    if not isinstance(prompt, str) or not isinstance(answer, str) or not (0 < len(prompt) <= 3000 and 0 < len(answer) <= 4500):
                        continue
                    words = terms(prompt)
                    if len(words) < 2:
                        continue
                    count += 1
                    db.execute("INSERT INTO examples VALUES(?,?,?,?)", (count, prompt, answer, json.dumps(row.get("source"), ensure_ascii=False)))
                    db.execute("INSERT INTO search(rowid,words) VALUES(?,?)", (count," ".join(words)))
            if count == 0:
                raise ValueError("Training split contained no indexable examples")
            db.executemany("INSERT INTO metadata VALUES(?,?)", [("training_sha256",sha.hexdigest()),("records",str(count))])
            db.commit()
        finally:
            db.close()
        tmp.rename(output)
    return count


class ExampleIndex:
    def __init__(self, path: Path):
        self.db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1", uri=True)

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def search(self, query, limit=2):
        if not 1 <= limit <= 8:
            raise ValueError("Example count must be between one and eight")
        keys = terms(query[:6000])[:80]
        if len(keys) < 2:
            return []
        slots = ",".join("?" for _ in keys)
        chosen = [r[0] for r in self.db.execute(
            f"SELECT term FROM vocabulary WHERE term IN ({slots}) ORDER BY doc,term LIMIT 12", keys
        )]
        if len(chosen)<2:
            return []
        match = " OR ".join('"'+t+'"' for t in chosen)
        found=[]
        for prompt, answer, src in self.db.execute(
            "SELECT e.prompt,e.response,e.source FROM search JOIN examples e ON e.id=search.rowid "
            "WHERE search MATCH ? ORDER BY bm25(search),search.rowid LIMIT 24", (match,)):
            if canonical(query)==canonical(prompt) or len(set(keys).intersection(terms(prompt)))<2:
                continue
            found.append(dict(prompt=prompt,response=answer,source=json.loads(src)))
            if len(found)==limit:
                break
        return found

    def messages(self, query, tokenizer, context_length, max_new_tokens, limit=2):
        history = ([{"role":"user","content":query}] if isinstance(query,str) else list(query))
        system = history[:1] if history and history[0]["role"]=="system" else []
        messages = history[len(system):]
        query = messages[-1]["content"]
        for sample in self.search(query,limit):
            pair=[{"role":"user","content":sample["prompt"]},{"role":"assistant","content":sample["response"]}]
            proposed=pair+messages
            n=len(tokenizer.apply_chat_template(system+proposed, tokenize=True, add_generation_prompt=True, return_dict=False))
            if n+max_new_tokens<=context_length:
                messages=proposed
        return system+messages


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps({"examples":build_index(a.train,a.out),"index":str(a.out)}))
