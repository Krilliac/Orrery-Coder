"""Prepare instruction data for both code-only answers and explained answers.

Derive interface constraints from already screened training solutions. Keep each
source item in its original split and never read an evaluation suite.
"""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import warnings

from orrery.prepare_coding_data import python_blocks, file_digest


def code_answer(response: str):
    solutions = []
    for block in python_blocks(response):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(block)
        except (SyntaxError, ValueError):
            continue
        public = [n for n in tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")]
        if not public:
            continue
        if len(public) != 1 or any(not isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef)) for n in tree.body):
            return None
        function = public[0]
        if any(f.decorator_list for f in tree.body if isinstance(f, ast.FunctionDef)):
            return None
        sig = f"def {function.name}({ast.unparse(function.args)})"
        solutions.append((sig, block.strip()))
    return solutions[0] if len(solutions) == 1 else None


def prepare(input_dir: Path, curriculum: Path, out: Path, seed: int):
    out.mkdir(parents=True, exist_ok=False)
    stats = {}
    keys = set()
    for split, course_file in (("dev","development.jsonl"),("train","train.jsonl")):
        source = input_dir / f"code_{split}.jsonl"
        course = curriculum / course_file
        randomizer = random.Random(seed)
        counter = Counter()
        rows = []
        def add(prompt, response, origin):
            key = " ".join(prompt.split())
            if key in keys:
                counter["duplicate_prompt_removed"] += 1
                return
            keys.add(key)
            rows.append({"prompt":prompt, "response":response, "source":origin})
        with source.open(encoding="utf8") as f:
            for line in f:
                row = json.loads(line)
                spec = code_answer(row["response"])
                if spec and randomizer.random() < 0.8:
                    signature, code = spec
                    instruction = randomizer.choice((
                        f"Use the signature {signature}. Return only Python code.",
                        f"Implement {signature}. Give the implementation without surrounding prose.",
                        f"The caller expects {signature}. Answer with the complete function.",
                    ))
                    add(row["prompt"].strip() + "\n\n" + instruction, code, row["source"])
                    counter["code_only"] += 1
                else:
                    add(row["prompt"], row["response"], row["source"])
                    counter["original"] += 1
        with course.open(encoding="utf8") as f:
            for line in f:
                row=json.loads(line)
                add(row["prompt"], row["response"], row["source"])
                counter["curriculum"] += 1
        randomizer.shuffle(rows)
        path=out/f"{split}.jsonl"
        with path.open("x",encoding="utf8") as f:
            for row in rows:
                f.write(json.dumps(row,ensure_ascii=False)+"\n")
        stats[split]={"rows":len(rows),"groups":dict(counter),"sha256":file_digest(path),
                      "source_sha256":file_digest(source),"curriculum_sha256":file_digest(course)}
    (out/"manifest.json").write_text(json.dumps({"seed":seed,"splits":stats},indent=2)+"\n",encoding="utf8")
    return stats


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir",type=Path,required=True)
    p.add_argument("--curriculum",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=837)
    args=p.parse_args()
    print(json.dumps(prepare(args.input_dir,args.curriculum,args.out,args.seed)))
