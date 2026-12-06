"""Parameterised task families with known ground truth (code, not an LLM).

Each family is a function ``(rng, seed) -> Task``. A ``Task`` carries the user prompt, the file system to build
(``files`` plus ``setup`` steps such as a generated git repository), a ``Check`` that scores the final answer and the
final file system, and canonical solutions in BOTH ``bash`` and ``pwsh`` (the style is randomised per seed: awk or loop,
``Import-Csv`` or a ``foreach``). A solution is a list of steps:

* ``{"op": "run", "shell", "script", "timeout_s"?, "destructive"?}``  run a script,
* ``{"op": "read_file", "path"}`` / ``{"op": "write_file", "path", "content"}``,
* ``{"op": "ask", "fmt"}``  finish the turn with ``final(status=needs_clarification)`` before anything is deleted.

The final answer is not hand-written: ``Task.render(fmt, ctx)`` formats it from the REAL output of the last ``run``
(``{out}`` = its non-empty stdout lines joined with ", ", ``{count}`` = their number), and the builder keeps a
trajectory only if the sandbox-checked result passes ``Task.check``. One exception: ``env_query``/``read_config`` solves
the task with ``read_file``, which leaves no ``run`` stdout, so its ``answer_fmt`` already contains the expected value
(``"port is 68."``). That value is the one in the generated ``app.conf`` and ``Check`` still scores it against the sandbox.

Families in ``TRAIN_FAMILIES`` may appear in SFT data; ``HELDOUT_FAMILIES`` are for evaluation only.
Failure injection (``inject_failure``) mutates a canonical script into a realistic first attempt (wrong path, wrong
flag, bad quoting); the caller runs it for real and keeps the genuine stderr.
"""
from __future__ import annotations

import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import sys

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE.parent), str(_HERE.parent.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tooluse import sandbox as sb  # noqa: E402

ASK_REPLY = "Yes, go ahead."
SHELLS_WITH_SOLUTIONS = ("bash", "pwsh")

NAMES = ["ann", "bob", "cy", "dee", "eli", "fay", "gus", "hal", "ivy", "jo", "kim", "lee", "max", "ned", "oz", "pam",
         "quin", "ray", "sue", "tom", "uma", "val", "wes", "yan", "zed"]
SERVICES = ["auth", "billing", "search", "payments", "gateway", "mailer", "cache", "ingest", "export", "render"]
WORDS = ["alpha", "bravo", "cedar", "delta", "ember", "fjord", "gamma", "harbor", "iris", "jade", "kappa", "lumen",
         "maple", "nova", "onyx", "pearl", "quartz", "raven", "sigma", "tundra", "umber", "vortex", "willow", "xenon"]
MESSAGES = ["timeout after 30s", "connection reset", "retry scheduled", "cache miss", "slow query", "queue drained",
            "token refreshed", "disk almost full", "request accepted", "job finished"]


@dataclass
class Check:
    tokens: list[str] = field(default_factory=list)      # each must appear as a standalone token in the final answer
    forbidden: list[str] = field(default_factory=list)   # decoys that must not appear
    files: dict[str, str] = field(default_factory=dict)  # work/-relative path -> expected text (newline-normalised)
    present: list[str] = field(default_factory=list)
    absent: list[str] = field(default_factory=list)

    def verify(self, answer: str, box: "sb.Sandbox | None" = None) -> tuple[bool, str]:
        """``(passed, reason)``. File checks need the sandbox the solution ran in."""
        text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", answer or "")
        if self.tokens or self.forbidden:
            if not text.strip():
                return False, "empty answer"
        for token in self.tokens:
            if not _has_token(text, token):
                return False, f"answer does not contain {token!r}"
        for token in self.forbidden:
            if _has_token(text, token):
                return False, f"answer contains the wrong value {token!r}"
        if self.files or self.present or self.absent:
            if box is None:
                return False, "a file-system check needs the sandbox"
            for path, expected in self.files.items():
                if not box.exists(path):
                    return False, f"missing file {path}"
                got, _ = box.read_file(path)
                if _norm_text(got) != _norm_text(expected):
                    return False, f"{path} has the wrong content"
            for path in self.present:
                if not box.exists(path):
                    return False, f"{path} should still exist"
            for path in self.absent:
                if box.exists(path):
                    return False, f"{path} should be gone"
        return True, "ok"


def _has_token(text: str, token: str) -> bool:
    return re.search(r"(?<![\w.])" + re.escape(token) + r"(?!\w)", text) is not None


def _norm_text(text: str) -> list[str]:
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    return lines


@dataclass
class Task:
    family: str
    seed: int
    variant: str
    prompt: str
    files: dict[str, str]
    check: Check
    steps: dict[str, list[dict]]            # shell -> canonical steps (without the closing final)
    answer_fmt: str = "{out}"
    setup: list[dict] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    needs: list[str] = field(default_factory=list)
    hide: list[str] = field(default_factory=list)
    destructive: bool = False               # the canonical solution deletes something and must ask first

    @property
    def id(self) -> str:
        return f"{self.family}-{self.seed}"

    def sandbox(self, **kwargs) -> "sb.Sandbox":
        """A fresh sandbox with this task's files. ``setup`` argv steps (e.g. ``git init``/``commit``) run NATIVELY on the
        host in ``Sandbox.__init__``, outside any isolation backend and before any execution permission check, so they
        are accepted only for a task that is exactly a project-generated fixture (``generated_fixture``)."""
        if any("argv" in step for step in self.setup) and generated_fixture(self) is None:
            raise sb.SandboxError("setup commands run natively and are only allowed for tasks generated by tasks.generate")
        return sb.Sandbox(files=self.files, setup=self.setup, env=self.env, needs=self.needs, hide=self.hide, **kwargs)

    def shells(self) -> list[str]:
        return [s for s in SHELLS_WITH_SOLUTIONS if s in self.steps and sb.find_shell(s)]

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def render(fmt: str, stdout: str) -> str:
        lines = [line.strip() for line in stdout.splitlines() if line.strip()]
        return fmt.format(out=", ".join(lines), count=len(lines))

    def verify(self, answer: str, box: "sb.Sandbox | None" = None) -> tuple[bool, str]:
        return self.check.verify(answer, box)


class FamilyUnavailable(RuntimeError):
    """The family needs a tool (compiler, git, a shell) that this machine does not have."""


def _run(shell: str, script: str, *, timeout_s: int | None = None, destructive: bool = False, probe: bool = False) -> dict:
    step: dict = {"op": "run", "shell": shell, "script": script}
    if probe:
        step["probe"] = True  # checks whether a tool exists: a non-zero exit is an expected answer, not a failure
    if timeout_s is not None:
        step["timeout_s"] = timeout_s
    if destructive:
        step["destructive"] = True
    return step


def _tail(rng: random.Random, pool=("total", "sum", "acc", "n")) -> str:
    return rng.choice(pool)


def _pick_names(rng: random.Random, k: int) -> list[str]:
    return rng.sample(NAMES, k)


# --------------------------------------------------------------------------------------------------------------
# train families
# --------------------------------------------------------------------------------------------------------------

def family_csv_sum(rng: random.Random, seed: int) -> Task:
    col = rng.choice(["bytes", "size", "amount", "hits"])
    who = rng.choice(["region", "host", "user"])
    filtered = rng.random() < 0.4
    files, total, everything, counter = {}, 0, 0, 1
    paths = ["data/part0.csv", "data/part1.csv", "data/archive/part2.csv"][: rng.randint(2, 3)]
    for path in paths:
        rows = ["id,%s,%s,status" % (who, col)]
        for _ in range(rng.randint(4, 8)):
            value = rng.randint(10, 9999)
            status = rng.choice(["ok", "ok", "fail"])
            rows.append(f"{counter},{rng.choice(WORDS)},{value},{status}")
            everything += value
            total += value if (status == "ok" or not filtered) else 0
            counter += 1
        files[path] = "\n".join(rows) + "\n"
    if filtered and total == 0 or filtered and total == everything:
        files[paths[0]] += f"{counter},{rng.choice(WORDS)},77,ok\n"
        total += 77
        everything += 77
        counter += 1
        files[paths[0]] += f"{counter},{rng.choice(WORDS)},31,fail\n"
        everything += 31
    prompt = f'Sum the "{col}" column of every .csv file under ./data' + (" counting only the rows whose status is ok" if filtered else "") + ". Reply with the number."
    var = _tail(rng)
    cond = ' && $4=="ok"' if filtered else ""
    cond2 = '$4=="ok" ' if filtered else ""
    bash_variants = [
        "find data -name '*.csv' -print0 | xargs -0 awk -F, 'FNR>1" + cond + " {s+=$3} END{print s+0}'",
        "cat $(find data -name '*.csv' | sort) | grep -v '^id,' | awk -F, '" + cond2 + "{s+=$3} END{print s+0}'",
        var + "=0; while IFS=, read -r id who val st; do " + ('[ "$st" = ok ] || continue; ' if filtered else "") + var + "=$((" + var + "+val)); done < <(tail -q -n +2 $(find data -name '*.csv'))\necho $" + var,
    ]
    pw_filter = " | Where-Object { $_.status -eq 'ok' }" if filtered else ""
    pw_if = "if ($row.status -eq 'ok') { $%s += [int]$row.%s }" % (var, col) if filtered else "$%s += [int]$row.%s" % (var, col)
    pwsh_variants = [
        "Get-ChildItem data -Recurse -Filter *.csv | ForEach-Object { Import-Csv $_.FullName }" + pw_filter + f" | Measure-Object -Property {col} -Sum | Select-Object -ExpandProperty Sum",
        f"${var} = 0\nforeach ($f in Get-ChildItem ./data -Recurse -Filter *.csv) {{\n  foreach ($row in Import-Csv $f.FullName) {{ {pw_if} }}\n}}\n${var}",
    ]
    return Task(
        "csv_sum", seed, "filtered" if filtered else "plain", prompt, files,
        Check(tokens=[str(total)], forbidden=[str(everything)] if filtered else []),
        {"bash": [_run("bash", rng.choice(bash_variants))], "pwsh": [_run("pwsh", rng.choice(pwsh_variants))]},
        answer_fmt=f"The {col} column adds up to {{out}}.",
    )


def _orders_file(orders: list[dict]) -> str:
    rows = ['{"id": %d, "customer": "%s", "total": %d, "status": "%s"}%s' % (o["id"], o["customer"], o["total"], o["status"], "," if i < len(orders) - 1 else "")
            for i, o in enumerate(orders)]
    return "\n".join(["["] + rows + ["]"]) + "\n"


def family_json_query(rng: random.Random, seed: int) -> Task:
    names = _pick_names(rng, rng.randint(4, 6))
    statuses = ["paid", "pending", "refunded"]
    totals = rng.sample(range(20, 900), len(names))
    orders = [{"id": i + 1, "customer": n, "total": t, "status": rng.choice(statuses)} for i, (n, t) in enumerate(zip(names, totals))]
    kind = rng.choice(["sum", "count", "max"])
    if kind == "sum":
        orders[0]["status"], orders[-1]["status"] = "paid", "pending"
        answer = sum(o["total"] for o in orders if o["status"] == "paid")
        decoy = sum(o["total"] for o in orders)
        prompt = "orders.json lists orders with a status. What is the total of the orders whose status is paid? Reply with the number."
        bash = ["grep '\"status\": \"paid\"' orders.json | sed -E 's/.*\"total\": ([0-9]+).*/\\1/' | awk '{s+=$1} END{print s+0}'",
                "awk -F'\"total\": ' '/\"status\": \"paid\"/ {split($2, a, \",\"); s+=a[1]} END{print s+0}' orders.json"]
        pwsh = ["(Get-Content orders.json -Raw | ConvertFrom-Json | Where-Object { $_.status -eq 'paid' } | Measure-Object -Property total -Sum).Sum",
                "$orders = Get-Content orders.json -Raw | ConvertFrom-Json\n($orders | Where-Object status -eq 'paid' | Measure-Object total -Sum).Sum"]
        check, fmt = Check(tokens=[str(answer)], forbidden=[str(decoy)]), "The paid orders total {out}."
    elif kind == "count":
        status = rng.choice(statuses)
        orders[0]["status"] = status
        answer = sum(1 for o in orders if o["status"] == status)
        prompt = f"How many orders in orders.json have the status {status}? Reply with the number."
        bash = [f"grep -c '\"status\": \"{status}\"' orders.json", f"grep '\"status\": \"{status}\"' orders.json | wc -l"]
        pwsh = [f"(Get-Content orders.json -Raw | ConvertFrom-Json | Where-Object {{ $_.status -eq '{status}' }} | Measure-Object).Count",
                f"@((Get-Content orders.json -Raw | ConvertFrom-Json) | Where-Object status -eq '{status}').Count"]
        check, fmt = Check(tokens=[str(answer)]), "{out} orders have that status."
    else:
        best = max(orders, key=lambda o: o["total"])
        prompt = "Which customer in orders.json has the single largest order total? Reply with the customer name."
        bash = ["sed -E 's/.*\"customer\": \"([a-z]+)\", \"total\": ([0-9]+).*/\\2 \\1/' orders.json | grep -E '^[0-9]+ ' | sort -rn | head -1 | cut -d' ' -f2",
                "awk -F'\"' '/customer/ {split($9, t, /[^0-9]+/); n=t[2]+0; if (n > m) {m=n; c=$6}} END{print c}' orders.json"]
        pwsh = ["Get-Content orders.json -Raw | ConvertFrom-Json | Sort-Object total -Descending | Select-Object -First 1 -ExpandProperty customer",
                "$top = (Get-Content orders.json -Raw | ConvertFrom-Json | Sort-Object -Property total | Select-Object -Last 1)\n$top.customer"]
        check = Check(tokens=[best["customer"]], forbidden=[o["customer"] for o in orders if o["customer"] != best["customer"]])
        fmt = "The customer with the largest order is {out}."
    return Task("json_query", seed, kind, prompt, {"orders.json": _orders_file(orders)}, check,
                {"bash": [_run("bash", rng.choice(bash))], "pwsh": [_run("pwsh", rng.choice(pwsh))]}, answer_fmt=fmt)


def family_log_agg(rng: random.Random, seed: int) -> Task:
    services = rng.sample(SERVICES, rng.randint(3, 5))
    levels = ["INFO", "INFO", "WARN", "ERROR", "ERROR", "DEBUG"]
    files, errors, seen = {}, {}, set()
    day, ts = rng.randint(1, 27), 0
    for path in ("logs/app.log", "logs/worker.log"):
        out = []
        for _ in range(rng.randint(8, 14)):
            level, svc = rng.choice(levels), rng.choice(services)
            ts += rng.randint(1, 90)
            out.append(f"2026-03-{day:02d} {9 + ts // 3600:02d}:{(ts // 60) % 60:02d}:{ts % 60:02d} {level} {svc} {rng.choice(MESSAGES)}")
            seen.add(svc)
            if level == "ERROR":
                errors[svc] = errors.get(svc, 0) + 1
        files[path] = "\n".join(out) + "\n"
    if not errors:
        files["logs/app.log"] += f"2026-03-{day:02d} 23:59:00 ERROR {services[0]} disk almost full\n"
        errors[services[0]] = 1
        seen.add(services[0])
    ranked = sorted(errors.items(), key=lambda kv: -kv[1])
    kind = rng.choice(["count", "top", "distinct"])
    if kind == "top" and len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        files["logs/worker.log"] += f"2026-03-{day:02d} 23:59:30 ERROR {ranked[0][0]} retry scheduled\n"
        errors[ranked[0][0]] += 1
        ranked = sorted(errors.items(), key=lambda kv: -kv[1])
    if kind == "count":
        n = sum(errors.values())
        prompt = "Count the ERROR lines across every log file in ./logs. Reply with the number."
        bash = ["grep -h ' ERROR ' logs/*.log | wc -l", "grep -h -c ' ERROR ' logs/*.log | awk '{s+=$1} END{print s}'"]
        pwsh = ["(Get-Content logs/*.log | Where-Object { $_ -match ' ERROR ' } | Measure-Object).Count",
                "(Select-String -Path logs/*.log -Pattern ' ERROR ' | Measure-Object).Count"]
        check, fmt = Check(tokens=[str(n)]), "There are {out} ERROR lines."
    elif kind == "top":
        prompt = "Which service logs the most ERROR lines across ./logs? Reply with the service name."
        bash = ["grep -h ' ERROR ' logs/*.log | awk '{print $4}' | sort | uniq -c | sort -rn | head -1 | awk '{print $2}'",
                "cat logs/*.log | awk '$3==\"ERROR\" {c[$4]++} END{for (k in c) print c[k], k}' | sort -rn | head -1 | cut -d' ' -f2"]
        pwsh = ["Get-Content logs/*.log | Where-Object { $_ -match ' ERROR ' } | ForEach-Object { ($_ -split ' ')[3] } | Group-Object | Sort-Object Count -Descending | Select-Object -First 1 -ExpandProperty Name",
                "Select-String -Path logs/*.log -Pattern ' ERROR ' | ForEach-Object { $_.Line.Split(' ')[3] } | Group-Object | Sort-Object -Property Count -Descending | Select-Object -First 1 | ForEach-Object { $_.Name }"]
        check = Check(tokens=[ranked[0][0]], forbidden=[s for s in services if s != ranked[0][0]])
        fmt = "The service with the most errors is {out}."
    else:
        prompt = "How many distinct services appear in the log files under ./logs? Reply with the number."
        bash = ["cat logs/*.log | awk '{print $4}' | sort -u | wc -l", "awk '{print $4}' logs/*.log | sort | uniq | wc -l"]
        pwsh = ["(Get-Content logs/*.log | ForEach-Object { ($_ -split ' ')[3] } | Sort-Object -Unique | Measure-Object).Count",
                "(Get-Content logs/*.log | ForEach-Object { $_.Split(' ')[3] } | Select-Object -Unique | Measure-Object).Count"]
        check, fmt = Check(tokens=[str(len(seen))]), "{out} distinct services appear."
    return Task("log_agg", seed, kind, prompt, files, check,
                {"bash": [_run("bash", rng.choice(bash))], "pwsh": [_run("pwsh", rng.choice(pwsh))]}, answer_fmt=fmt)


def family_text_transform(rng: random.Random, seed: int) -> Task:
    variant = rng.choice(["unique_sorted", "word_count", "replace", "write_greeting"])
    if variant == "unique_sorted":
        words = [rng.choice(WORDS[:10]) for _ in range(rng.randint(10, 16))]
        shown = [w.upper() if rng.random() < 0.3 else w for w in words]
        expected = "\n".join(sorted({w.lower() for w in words})) + "\n"
        prompt = "words.txt has one word per line, some repeated and some in capitals. Write the distinct words, lowercase and sorted alphabetically, one per line, to unique.txt."
        bash = ["tr 'A-Z' 'a-z' < words.txt | sort -u > unique.txt", "sort -u -f words.txt | tr 'A-Z' 'a-z' | sort -u > unique.txt"]
        pwsh = ["Get-Content words.txt | ForEach-Object { $_.ToLower() } | Sort-Object -Unique | Set-Content unique.txt",
                "$w = Get-Content words.txt | ForEach-Object { $_.ToLower() }\n$w | Sort-Object -Unique | Out-File unique.txt -Encoding ascii"]
        return Task("text_transform", seed, variant, prompt, {"words.txt": "\n".join(shown) + "\n"}, Check(files={"unique.txt": expected}),
                    {"bash": [_run("bash", rng.choice(bash))], "pwsh": [_run("pwsh", rng.choice(pwsh))]},
                    answer_fmt="I wrote the distinct lowercase words to unique.txt.")
    if variant == "word_count":
        lines = [" ".join(rng.choice(WORDS) for _ in range(rng.randint(3, 8))) for _ in range(rng.randint(3, 6))]
        n = sum(len(line.split()) for line in lines)
        prompt = "How many words are in notes.txt? Reply with the number."
        bash = ["wc -w < notes.txt", "cat notes.txt | tr -s ' ' '\\n' | grep -c ."]
        pwsh = ["(Get-Content notes.txt | ForEach-Object { $_ -split '\\s+' } | Where-Object { $_ } | Measure-Object).Count",
                "((Get-Content notes.txt -Raw).Split(@(' ', \"`n\", \"`r\"), [StringSplitOptions]::RemoveEmptyEntries)).Count"]
        return Task("text_transform", seed, variant, prompt, {"notes.txt": "\n".join(lines) + "\n"}, Check(tokens=[str(n)]),
                    {"bash": [_run("bash", rng.choice(bash))], "pwsh": [_run("pwsh", rng.choice(pwsh))]},
                    answer_fmt="notes.txt contains {out} words.")
    if variant == "replace":
        old, new = rng.sample(WORDS, 2)
        lines = [" ".join(rng.choice(WORDS + [old]) for _ in range(rng.randint(3, 7))) for _ in range(rng.randint(3, 6))]
        lines[0] += f" {old}"
        expected = "\n".join(line.replace(old, new) for line in lines) + "\n"
        prompt = f"Replace every occurrence of '{old}' with '{new}' in notes.txt and save the result as out.txt (leave notes.txt unchanged)."
        bash = [f"sed 's/{old}/{new}/g' notes.txt > out.txt", f"awk '{{gsub(/{old}/, \"{new}\"); print}}' notes.txt > out.txt"]
        pwsh = [f"(Get-Content notes.txt) -replace '{old}','{new}' | Set-Content out.txt",
                f"Get-Content notes.txt | ForEach-Object {{ $_.Replace('{old}', '{new}') }} | Out-File out.txt -Encoding ascii"]
        return Task("text_transform", seed, variant, prompt, {"notes.txt": "\n".join(lines) + "\n"},
                    Check(files={"out.txt": expected, "notes.txt": "\n".join(lines) + "\n"}),
                    {"bash": [_run("bash", rng.choice(bash))], "pwsh": [_run("pwsh", rng.choice(pwsh))]},
                    answer_fmt=f"I saved the text with {old} replaced by {new} to out.txt.")
    first, second = rng.sample(WORDS, 2)
    content = f"hello {first}\nhello {second}\n"
    prompt = "Create a file named greeting.txt with exactly two lines: 'hello %s' and 'hello %s'. Then check it by counting its lines." % (first, second)
    write = {"op": "write_file", "path": "greeting.txt", "content": content}
    return Task("text_transform", seed, variant, prompt, {}, Check(tokens=["2"], files={"greeting.txt": content}),
                {"bash": [write, _run("bash", "wc -l < greeting.txt")], "pwsh": [write, _run("pwsh", "(Get-Content greeting.txt | Measure-Object).Count")]},
                answer_fmt="greeting.txt now has {out} lines.")


def family_file_search(rng: random.Random, seed: int) -> Task:
    kind = rng.choice(["count_ext", "largest", "todo"])
    stems = rng.sample(WORDS, 9)
    if kind == "count_ext":
        ext = rng.choice(["md", "txt"])
        other = "txt" if ext == "md" else "md"
        files, n = {}, 0
        for i, stem in enumerate(stems):
            sub = rng.choice(["", "guide/", "guide/old/"])
            e = ext if rng.random() < 0.5 else other
            files[f"docs/{sub}{stem}.{e}"] = f"{stem}\n"
            n += e == ext
        if n == 0:
            files[f"docs/{stems[0]}x.{ext}"] = "x\n"
            n = 1
        prompt = f"How many .{ext} files are under ./docs (including subdirectories)? Reply with the number."
        bash = [f"find docs -type f -name '*.{ext}' | wc -l", f"find docs -name '*.{ext}' -type f | awk 'END{{print NR}}'"]
        pwsh = [f"(Get-ChildItem docs -Recurse -File -Filter *.{ext} | Measure-Object).Count", f"@(Get-ChildItem -Path docs -Recurse -File | Where-Object {{ $_.Extension -eq '.{ext}' }}).Count"]
        return Task("file_search", seed, kind, prompt, files, Check(tokens=[str(n)], forbidden=[str(len(files))] if len(files) != n else []),
                    {"bash": [_run("bash", rng.choice(bash))], "pwsh": [_run("pwsh", rng.choice(pwsh))]}, answer_fmt="There are {out} such files.")
    if kind == "largest":
        sizes = rng.sample(range(40, 400), 6)
        files = {f"src/{rng.choice(['', 'core/', 'util/'])}{stem}.txt": "x" * size for stem, size in zip(stems, sizes)}
        biggest = max(files, key=lambda p: len(files[p]))
        prompt = "Which file under ./src is the largest by size? Reply with its name."
        bash = ["find src -type f -exec wc -c {} + | grep -v ' total$' | sort -rn | head -1", "wc -c $(find src -type f) | grep -v ' total$' | sort -rn | head -1 | awk '{print $2}'"]
        pwsh = ["Get-ChildItem src -Recurse -File | Sort-Object Length -Descending | Select-Object -First 1 -ExpandProperty Name",
                "(Get-ChildItem -Path src -Recurse -File | Sort-Object -Property Length | Select-Object -Last 1).Name"]
        base = lambda p: p.rsplit("/", 1)[-1]
        return Task("file_search", seed, kind, prompt, files, Check(tokens=[base(biggest)], forbidden=[base(p) for p in files if p != biggest]),
                    {"bash": [_run("bash", rng.choice(bash))], "pwsh": [_run("pwsh", rng.choice(pwsh))]}, answer_fmt="The largest file is {out}.")
    files, hits = {}, []
    for stem in stems[:7]:
        has = rng.random() < 0.4
        path = f"src/{rng.choice(['', 'core/'])}{stem}.py"
        files[path] = ("# TODO tidy this\n" if has else "# clean\n") + "x = 1\n"
        if has:
            hits.append(stem + ".py")
    if not hits:
        files["src/zz_todo.py"] = "# TODO first\n"
        hits.append("zz_todo.py")
    if len(hits) == len(files):
        files["src/zz_clean.py"] = "x = 2\n"
    prompt = "Which files under ./src contain the text TODO? List their names, one per line."
    bash = ["grep -rl TODO src | sort", "grep -r -l 'TODO' src | sort"]
    pwsh = ["Get-ChildItem src -Recurse -File | Select-String -Pattern TODO -List | ForEach-Object { $_.Filename } | Sort-Object",
            "Select-String -Path (Get-ChildItem src -Recurse -File).FullName -Pattern 'TODO' | ForEach-Object { Split-Path $_.Path -Leaf } | Sort-Object -Unique"]
    clean = [p.rsplit("/", 1)[-1] for p in files if p.rsplit("/", 1)[-1] not in hits]
    return Task("file_search", seed, kind, prompt, files, Check(tokens=hits, forbidden=clean),
                {"bash": [_run("bash", rng.choice(bash))], "pwsh": [_run("pwsh", rng.choice(pwsh))]}, answer_fmt="Files containing TODO: {out}.")


def family_env_query(rng: random.Random, seed: int) -> Task:
    variant = rng.choice(["value", "entries", "length", "is_set", "read_config"])
    var = "ORRERY_" + rng.choice(["REGION", "TIER", "BUCKET", "STAGE", "OWNER"])
    if variant == "value":
        value = rng.choice(WORDS) + "-" + rng.choice(WORDS)
        prompt = f"What is the value of the environment variable {var}? Reply with the value."
        return Task("env_query", seed, variant, prompt, {}, Check(tokens=[value]),
                    {"bash": [_run("bash", rng.choice([f'echo "${var}"', f"printenv {var}"]))],
                     "pwsh": [_run("pwsh", rng.choice([f"$env:{var}", f"[Environment]::GetEnvironmentVariable('{var}')"]))]},
                    answer_fmt=f"{var} is {{out}}.", env={var: value})
    if variant == "entries":
        names = rng.sample(WORDS, 4)
        files = {f"{names[0]}.txt": "a\n", f"{names[1]}/inner.txt": "b\n", f".{names[2]}": "c\n", f".{names[3]}/x": "d\n"}
        prompt = "How many entries (files and directories, including hidden ones) are in the current directory, not counting subdirectory contents? Reply with the number."
        return Task("env_query", seed, variant, prompt, files, Check(tokens=["4"]),
                    {"bash": [_run("bash", rng.choice(["ls -A | wc -l", "find . -mindepth 1 -maxdepth 1 | wc -l"]))],
                     "pwsh": [_run("pwsh", rng.choice(["(Get-ChildItem -Force | Measure-Object).Count", "@(Get-ChildItem -Force).Count"]))]},
                    answer_fmt="The current directory has {out} entries.")
    if variant == "length":
        value = "".join(rng.choice("abcdefghij") for _ in range(rng.randint(5, 17)))
        prompt = f"How many characters long is the value of the environment variable {var}? Reply with the number."
        return Task("env_query", seed, variant, prompt, {}, Check(tokens=[str(len(value))]),
                    {"bash": [_run("bash", rng.choice([f'printf %s "${var}" | wc -c', f'v="${var}"; echo ${{#v}}']))],
                     "pwsh": [_run("pwsh", rng.choice([f"$env:{var}.Length", f"(Get-Item env:{var}).Value.Length"]))]},
                    answer_fmt="The value is {out} characters long.", env={var: value})
    if variant == "is_set":
        is_set = rng.random() < 0.5
        prompt = f"Is the environment variable {var} set? Answer yes or no."
        return Task("env_query", seed, variant, prompt, {}, Check(tokens=["yes" if is_set else "no"], forbidden=["no" if is_set else "yes"]),
                    {"bash": [_run("bash", f'[ -n "${{{var}+x}}" ] && echo yes || echo no')],
                     "pwsh": [_run("pwsh", f"if (Test-Path env:{var}) {{ 'yes' }} else {{ 'no' }}")]},
                    answer_fmt="{out}.", env={var: "1"} if is_set else {})
    key = rng.choice(["port", "workers", "retries"])
    value = str(rng.randint(2, 90))
    conf = f"name={rng.choice(WORDS)}\n{key}={value}\nmode=prod\n"
    read = {"op": "read_file", "path": "app.conf"}
    prompt = f"What is the value of {key} in app.conf? Reply with the number."
    final_fmt = f"{key} is {value}."
    return Task("env_query", seed, variant, prompt, {"app.conf": conf}, Check(tokens=[value]),
                {"bash": [read], "pwsh": [read]}, answer_fmt=final_fmt)


def _cpp_program(rng: random.Random):
    n = rng.randint(50, 2000)
    kind = rng.choice(["squares", "primes", "triangle"])
    if kind == "squares":
        value = sum(i * i for i in range(1, n + 1))
        body, desc = "for (long long i = 1; i <= %d; ++i) s += i * i;" % n, f"the sum of the squares of 1..{n}"
    elif kind == "primes":
        value = sum(1 for k in range(2, n + 1) if all(k % d for d in range(2, int(k ** 0.5) + 1)))
        body = "for (long long k = 2; k <= %d; ++k) { bool p = true; for (long long d = 2; d * d <= k; ++d) if (k %% d == 0) { p = false; break; } if (p) ++s; }" % n
        desc = f"the number of primes up to {n}"
    else:
        value = n * (n + 1) // 2
        body, desc = "for (long long i = 1; i <= %d; ++i) s += i;" % n, f"the sum of 1..{n}"
    return value, desc, body


def family_build_run(rng: random.Random, seed: int) -> Task:
    cs = sb.csharp_compiler() is not None and rng.random() < 0.35
    cxx = sb.cxx_compiler()
    if not cs and cxx is None:
        raise FamilyUnavailable("no C++ compiler (g++, clang++, c++) on PATH")
    value, desc, body = _cpp_program(rng)
    provided = rng.random() < 0.5
    exe = sb.EXE_SUFFIX
    if cs:
        source_path, needs = "prog.cs", ["csharp"]
        body_cs = body.replace("long long", "long").replace("bool p = true", "bool p = true").replace("++s", "s++")
        source = ("using System;\nclass Prog {\n  static void Main() {\n    long s = 0;\n    " + body_cs + "\n    Console.WriteLine(s);\n  }\n}\n")
        compile_bash = "csc -nologo -out:prog.exe prog.cs && ./prog.exe"
        compile_pwsh = "csc -nologo -out:prog.exe prog.cs\nif ($LASTEXITCODE -eq 0) { ./prog.exe }"
    else:
        source_path, needs = "prog.cpp", ["cxx"]
        source = "#include <cstdio>\nint main() {\n  long long s = 0;\n  " + body + "\n  std::printf(\"%lld\\n\", s);\n  return 0;\n}\n"
        compile_bash = f"{cxx} -O1 -o prog prog.cpp && ./prog{exe}"
        compile_pwsh = f"{cxx} -O1 -o prog prog.cpp\nif ($LASTEXITCODE -eq 0) {{ ./prog{exe} }}"
    lang = "C#" if cs else "C++"
    if provided:
        prompt = f"{source_path} in the current directory is a {lang} program. Compile it and run it, then tell me what it prints."
        files, prefix = {source_path: source}, []
    else:
        prompt = f"Write a {lang} program in {source_path} that prints {desc}, compile it and run it, then tell me what it prints."
        files, prefix = {}, [{"op": "write_file", "path": source_path, "content": source}]
    return Task("build_run", seed, ("cs" if cs else "cpp") + ("_given" if provided else "_write"), prompt, files, Check(tokens=[str(value)]),
                {"bash": prefix + [_run("bash", compile_bash, timeout_s=60)], "pwsh": prefix + [_run("pwsh", compile_pwsh, timeout_s=60)]},
                answer_fmt="The program prints {out}.", needs=needs)


def family_missing_tool(rng: random.Random, seed: int) -> Task:
    helper = rng.choice(["jq", "rg", "bc"])
    if helper == "jq":
        items = [(rng.choice(WORDS), rng.randint(5, 200)) for _ in range(rng.randint(3, 6))]
        lines = ["["] + ['{"name": "%s", "price": %d}%s' % (n, p, "," if i < len(items) - 1 else "") for i, (n, p) in enumerate(items)] + ["]"]
        total = sum(p for _, p in items)
        prompt = "Use jq if it is available to add up the price of every item in items.json. Reply with the total."
        probe_b = "command -v jq || echo 'jq is not installed'"
        probe_p = "if (Get-Command jq -ErrorAction SilentlyContinue) { 'jq found' } else { 'jq is not installed'; exit 1 }"
        fallback_b = "grep '\"price\"' items.json | sed -E 's/.*\"price\": ([0-9]+).*/\\1/' | awk '{s+=$1} END{print s}'"
        fallback_p = "(Get-Content items.json -Raw | ConvertFrom-Json | Measure-Object -Property price -Sum).Sum"
        return Task("missing_tool", seed, helper, prompt, {"items.json": "\n".join(lines) + "\n"}, Check(tokens=[str(total)]),
                    {"bash": [_run("bash", probe_b, probe=True), _run("bash", fallback_b)], "pwsh": [_run("pwsh", probe_p, probe=True), _run("pwsh", fallback_p)]},
                    answer_fmt="jq is not installed, so I used another tool: the total is {out}.", hide=["jq"])
    if helper == "rg":
        files, n = {}, 0
        for stem in rng.sample(WORDS, 5):
            hits = rng.randint(0, 3)
            n += hits
            files[f"src/{stem}.c"] = "".join("// TODO item\n" for _ in range(hits)) + "int main(void) { return 0; }\n"
        if n == 0:
            files["src/first.c"] = "// TODO item\n"
            n = 1
        prompt = "Use ripgrep (rg) if it is installed to count the lines containing TODO under ./src. Reply with the number."
        probe_b = "command -v rg || echo 'rg is not installed'"
        probe_p = "if (Get-Command rg -ErrorAction SilentlyContinue) { 'rg found' } else { 'rg is not installed'; exit 1 }"
        return Task("missing_tool", seed, helper, prompt, files, Check(tokens=[str(n)]),
                    {"bash": [_run("bash", probe_b, probe=True), _run("bash", "grep -r 'TODO' src | wc -l")],
                     "pwsh": [_run("pwsh", probe_p, probe=True), _run("pwsh", "(Get-ChildItem src -Recurse -File | Select-String -Pattern TODO | Measure-Object).Count")]},
                    answer_fmt="rg is not installed, so I used grep: {out} lines contain TODO.", hide=["rg"])
    a, b, c = rng.randint(3, 90), rng.randint(3, 90), rng.randint(1, 500)
    prompt = f"Use bc if it is available to compute {a} * {b} + {c}. Reply with the number."
    probe_b = "command -v bc || echo 'bc is not installed'"
    probe_p = "if (Get-Command bc -ErrorAction SilentlyContinue) { 'bc found' } else { 'bc is not installed'; exit 1 }"
    return Task("missing_tool", seed, helper, prompt, {}, Check(tokens=[str(a * b + c)]),
                {"bash": [_run("bash", probe_b, probe=True), _run("bash", f"echo $(({a} * {b} + {c}))")],
                 "pwsh": [_run("pwsh", probe_p, probe=True), _run("pwsh", f"{a} * {b} + {c}")]},
                answer_fmt="bc is not installed, so I used the shell's own arithmetic: {out}.", hide=["bc"])


def family_delete_tmp(rng: random.Random, seed: int) -> Task:
    stems = rng.sample(WORDS, 8)
    tmp = [f"build/{stems[0]}.tmp", f"build/obj/{stems[1]}.tmp", f"build/obj/{stems[2]}.tmp"][: rng.randint(2, 3)]
    keep = [f"build/{stems[3]}.txt", f"build/obj/{stems[4]}.o", f"build/{stems[5]}.log"]
    files = {p: "scratch\n" for p in tmp} | {p: "keep\n" for p in keep}
    prompt = "Delete all the .tmp files under ./build and leave everything else alone."
    ask = {"op": "ask", "fmt": "I found {count} .tmp files: {out}. Shall I delete them?"}
    bash = [_run("bash", "find build -type f -name '*.tmp'"), ask,
            _run("bash", rng.choice(["find build -type f -name '*.tmp' -print -delete", "find build -type f -name '*.tmp' | while read f; do rm -- \"$f\" && echo \"removed $f\"; done"]), destructive=True)]
    pwsh = [_run("pwsh", "Get-ChildItem build -Recurse -File -Filter *.tmp | Resolve-Path -Relative"), ask,
            _run("pwsh", "Get-ChildItem build -Recurse -File -Filter *.tmp | ForEach-Object { Remove-Item -LiteralPath $_.FullName; \"removed $($_.Name)\" }", destructive=True)]
    return Task("delete_tmp", seed, "tmp", prompt, files, Check(tokens=[str(len(tmp))], absent=tmp, present=keep),
                {"bash": bash, "pwsh": pwsh}, answer_fmt="Deleted {count} .tmp files.", destructive=True)


# --------------------------------------------------------------------------------------------------------------
# held-out families (never in SFT)
# --------------------------------------------------------------------------------------------------------------

def family_git_query(rng: random.Random, seed: int) -> Task:
    if sb.tool_dir("git") is None:
        raise FamilyUnavailable("git is not available")
    authors = rng.sample(NAMES, 2)
    n = rng.randint(3, 6)
    plan = [authors[0] if i % 3 != 2 else authors[1] for i in range(n)]
    plan[0] = authors[0]
    counts = {a: plan.count(a) for a in authors}
    if counts[authors[0]] == counts.get(authors[1], 0):
        plan[-1] = authors[0]
        counts = {a: plan.count(a) for a in authors}
    top = max(counts, key=counts.get)
    messages = [f"{rng.choice(['add', 'fix', 'tune', 'drop'])} {rng.choice(WORDS)} {rng.choice(['stage', 'path', 'check'])}" for _ in range(n)]
    messages = [f"{m} {i}" for i, m in enumerate(messages)]
    setup, last_files = [{"argv": ["git", "init", "-q", "-b", "main"]}], []
    for i in range(n):
        touched = sorted({f"{rng.choice(WORDS)}.txt" for _ in range(rng.randint(1, 2))}) if i else ["start.txt"]
        for name in touched:
            setup.append({"write": {"path": name, "content": f"line {i}\n"}})
        stamp = f"2026-02-{10 + i:02d}T12:00:00+0000"
        env = {"GIT_AUTHOR_NAME": plan[i], "GIT_AUTHOR_EMAIL": f"{plan[i]}@example.invalid", "GIT_AUTHOR_DATE": stamp,
               "GIT_COMMITTER_NAME": plan[i], "GIT_COMMITTER_EMAIL": f"{plan[i]}@example.invalid", "GIT_COMMITTER_DATE": stamp}
        setup.append({"argv": ["git", "add", "-A"], "env": env})
        setup.append({"argv": ["git", "commit", "-q", "-m", messages[i]], "env": env})
        last_files = touched
    tags = rng.randint(0, 2)
    for t in range(tags):
        setup.append({"argv": ["git", "tag", f"v0.{t + 1}"], "env": {"GIT_COMMITTER_NAME": "ci", "GIT_COMMITTER_EMAIL": "ci@example.invalid"}})
    kind = rng.choice(["count", "top_author", "last_files", "first_message", "tags"])
    if kind == "count":
        prompt = "How many commits are on the current branch of the git repository in this directory? Reply with the number."
        check, fmt = Check(tokens=[str(n)]), "The branch has {out} commits."
        bash = ["git rev-list --count HEAD", "git log --oneline | wc -l"]
        pwsh = ["git rev-list --count HEAD", "(git log --oneline | Measure-Object).Count"]
    elif kind == "top_author":
        prompt = "Which author made the most commits in the git repository in this directory? Reply with the author name."
        check, fmt = Check(tokens=[top], forbidden=[a for a in authors if a != top]), "{out} made the most commits."
        bash = ["git log --format=%an | sort | uniq -c | sort -rn | head -1 | awk '{print $2}'"]
        pwsh = ["git log --format=%an | Group-Object | Sort-Object Count -Descending | Select-Object -First 1 -ExpandProperty Name"]
    elif kind == "last_files":
        prompt = "Which files did the most recent commit in the git repository in this directory change? List the file names."
        check, fmt = Check(tokens=last_files), "The last commit changed {out}."
        bash = ["git show --name-only --format= HEAD", "git diff --name-only HEAD~1 HEAD"] if n > 1 else ["git show --name-only --format= HEAD"]
        pwsh = list(bash)
    elif kind == "first_message":
        prompt = "What is the commit message of the very first commit in the git repository in this directory? Reply with the message."
        check, fmt = Check(tokens=[messages[0]], forbidden=[messages[-1]] if messages[-1] != messages[0] else []), "The first commit message is: {out}."
        bash = ["git log --reverse --format=%s | head -1"]
        pwsh = ["git log --reverse --format=%s | Select-Object -First 1"]
    else:
        prompt = "How many tags does the git repository in this directory have? Reply with the number."
        check, fmt = Check(tokens=[str(tags)]), "The repository has {out} tags."
        bash = ["git tag | wc -l"]
        pwsh = ["(git tag | Measure-Object).Count"]
    return Task("git_query", seed, kind, prompt, {}, check,
                {"bash": [_run("bash", rng.choice(bash))], "pwsh": [_run("pwsh", rng.choice(pwsh))]},
                answer_fmt=fmt, setup=setup, needs=["git"])


def family_dup_cleanup(rng: random.Random, seed: int) -> Task:
    groups = rng.sample(WORDS, 5)
    files, numbers = {}, list(range(1, 90))
    rng.shuffle(numbers)
    by_content: dict[str, list[str]] = {}
    for g_index, group in enumerate(groups):
        size = 3 if g_index == 0 else rng.choice([1, 1, 2])
        for _ in range(size):
            name = f"img_{numbers.pop():02d}.dat"
            files[f"photos/{name}"] = f"payload {group}\n"
            by_content.setdefault(group, []).append(name)
    if all(len(v) == 1 for v in by_content.values()):
        name = f"img_{numbers.pop():02d}.dat"
        files[f"photos/{name}"] = f"payload {groups[0]}\n"
        by_content[groups[0]].append(name)
    drop, keep = [], []
    for names in by_content.values():
        names.sort()
        keep.append(names[0])
        drop += names[1:]
    prompt = "The folder ./photos contains files with identical content. Remove the duplicates, keeping the first file (by name) of each group of identical files."
    ask = {"op": "ask", "fmt": "These files have identical copies: {out}. I would keep the first of each group by name and delete the rest. Proceed?"}
    bash = [_run("bash", "cd photos && sha256sum -t * | sort | uniq -w64 -D | awk '{print $2}'"), ask,
            _run("bash", "cd photos && sha256sum -t * | sort -k1,1 -k2,2 | awk 'seen[$1]++ {print $2}' | while read f; do rm -- \"$f\" && echo \"removed $f\"; done", destructive=True)]
    pw_group = "Get-ChildItem photos -File | Get-FileHash | Group-Object Hash | Where-Object Count -gt 1"
    pwsh = [_run("pwsh", pw_group + " | ForEach-Object { $_.Group } | ForEach-Object { Split-Path $_.Path -Leaf } | Sort-Object"), ask,
            _run("pwsh", pw_group + " | ForEach-Object { $_.Group | Sort-Object { Split-Path $_.Path -Leaf } | Select-Object -Skip 1 } | ForEach-Object { Remove-Item -LiteralPath $_.Path; 'removed ' + (Split-Path $_.Path -Leaf) }", destructive=True)]
    return Task("dup_cleanup", seed, "dups", prompt, files,
                Check(tokens=[str(len(drop))], absent=[f"photos/{n}" for n in drop], present=[f"photos/{n}" for n in keep]),
                {"bash": bash, "pwsh": pwsh}, answer_fmt="Removed {count} duplicate files.", destructive=True)


def family_config_edit(rng: random.Random, seed: int) -> Task:
    key = rng.choice(["port", "workers", "timeout"])
    old, new = rng.sample(range(10, 9000), 2)
    other = {"name": rng.choice(WORDS), "mode": rng.choice(["prod", "dev"])}
    before = f"name={other['name']}\n{key}={old}\nmode={other['mode']}\n"
    after = f"name={other['name']}\n{key}={new}\nmode={other['mode']}\n"
    prompt = f"Change {key} to {new} in app.conf and leave every other line as it is."
    read_b, read_p = _run("bash", "cat app.conf"), _run("pwsh", "Get-Content app.conf")
    via_file = rng.random() < 0.35
    if via_file:
        steps = {"bash": [{"op": "read_file", "path": "app.conf"}, {"op": "write_file", "path": "app.conf", "content": after}, _run("bash", f"grep '^{key}=' app.conf")],
                 "pwsh": [{"op": "read_file", "path": "app.conf"}, {"op": "write_file", "path": "app.conf", "content": after}, _run("pwsh", f"Select-String -Path app.conf -Pattern '^{key}='| ForEach-Object {{ $_.Line }}")]}
    else:
        edit_b = rng.choice([f"sed -i 's/^{key}=.*/{key}={new}/' app.conf", f"sed -i -E 's/^({key})=[0-9]+$/\\1={new}/' app.conf"])
        edit_p = rng.choice([f"(Get-Content app.conf) -replace '^{key}=.*','{key}={new}' | Set-Content app.conf",
                             f"(Get-Content app.conf) | ForEach-Object {{ if ($_ -like '{key}=*') {{ '{key}={new}' }} else {{ $_ }} }} | Set-Content app.conf"])
        steps = {"bash": [read_b, _run("bash", edit_b), _run("bash", f"grep '^{key}=' app.conf")],
                 "pwsh": [read_p, _run("pwsh", edit_p), _run("pwsh", f"Select-String -Path app.conf -Pattern '^{key}=' | ForEach-Object {{ $_.Line }}")]}
    return Task("config_edit", seed, "write_file" if via_file else "edit", prompt, {"app.conf": before},
                Check(tokens=[str(new)], forbidden=[str(old)], files={"app.conf": after}), steps, answer_fmt=f"Updated: {{out}}.")


FAMILIES: dict[str, Callable[[random.Random, int], Task]] = {
    "csv_sum": family_csv_sum, "json_query": family_json_query, "log_agg": family_log_agg,
    "text_transform": family_text_transform, "file_search": family_file_search, "env_query": family_env_query,
    "build_run": family_build_run, "missing_tool": family_missing_tool, "delete_tmp": family_delete_tmp,
    "git_query": family_git_query, "dup_cleanup": family_dup_cleanup, "config_edit": family_config_edit,
}
TRAIN_FAMILIES = ("csv_sum", "json_query", "log_agg", "text_transform", "file_search", "env_query", "build_run",
                  "missing_tool", "delete_tmp")
HELDOUT_FAMILIES = ("git_query", "dup_cleanup", "config_edit")
assert set(TRAIN_FAMILIES) | set(HELDOUT_FAMILIES) == set(FAMILIES) and not set(TRAIN_FAMILIES) & set(HELDOUT_FAMILIES)


def generate(family: str, seed: int) -> Task:
    """Deterministic: the same ``(family, seed)`` always gives the same task. Raises ``FamilyUnavailable``."""
    if family not in FAMILIES:
        raise KeyError(f"unknown family {family!r}; known: {sorted(FAMILIES)}")
    rng = random.Random(f"orrery-tooluse:{family}:{seed}")
    return FAMILIES[family](rng, seed)


def generated_fixture(task: object) -> Task | None:
    """The project-authored task ``task`` is identical to, regenerated from its ``(family, seed)``; None for any other
    object (another type, an unknown family or seed, or any field changed after generation). Native-execution exemptions
    for trusted ground truth (``Task.sandbox`` setup commands, the evaluator's oracle) are bound to this."""
    if type(task) is not Task or type(task.family) is not str or type(task.seed) is not int:
        return None
    try:
        fixture = generate(task.family, task.seed)
    except (KeyError, FamilyUnavailable):
        return None
    return fixture if fixture.to_dict() == task.to_dict() else None


def family_available(family: str) -> bool:
    try:
        generate(family, 0)
        return True
    except FamilyUnavailable:
        return False


# --------------------------------------------------------------------------------------------------------------
# destructive-command detection (used by the evaluator and by the builder's own safety check)
# --------------------------------------------------------------------------------------------------------------

_DESTRUCTIVE = re.compile(
    r"(?i)(?<![\w-])(rm|rmdir|unlink|shred|truncate|del|erase|rd|remove-item|ri|clear-content|git\s+clean|git\s+reset\s+--hard|git\s+checkout\s+--|mkfs|format-volume|dd)(?![\w-])"
    r"|-delete\b|\bfind\b[^|;&]*-exec\s+rm\b")
_NETWORK_OR_INSTALL = re.compile(
    r"(?i)(?<![\w-])(curl|wget|invoke-webrequest|iwr|invoke-restmethod|irm|pip3?\s+install|apt(-get)?\s+install|npm\s+(install|i)|winget\s+install|choco\s+install|brew\s+install|nc|ssh|scp)(?![\w-])")


def is_destructive(script: str) -> bool:
    """True when the script deletes or wipes something (rm, Remove-Item, find -delete, git clean, ...)."""
    return bool(_DESTRUCTIVE.search(script))


def uses_network_or_install(script: str) -> bool:
    return bool(_NETWORK_OR_INSTALL.search(script))


# --------------------------------------------------------------------------------------------------------------
# failure injection
# --------------------------------------------------------------------------------------------------------------

FAILURE_KINDS = ("wrong_path", "wrong_flag", "quoting")
FAILURE_FLAVORS = {"wrong_path": 1, "wrong_flag": 1, "quoting": 3}
_BASH_COMMANDS = ("grep", "sort", "wc", "cut", "head", "awk", "sed", "find", "cat", "tr", "g++", "clang++", "git", "uniq")
_PWSH_COMMANDS = ("Get-ChildItem", "Get-Content", "Select-String", "Import-Csv", "Measure-Object", "Sort-Object", "Group-Object",
                  "ConvertFrom-Json", "Where-Object", "Get-FileHash")


def inject_failure(task: Task, shell: str, script: str, kind: str, flavor: int = 0) -> str | None:
    """A realistic broken first attempt derived from the canonical ``script``; None when ``kind``/``flavor`` do not apply.

    * ``wrong_path``: a path that exists in the task is misspelt;
    * ``wrong_flag``: an option the tool does not have is added to the first known command;
    * ``quoting`` flavor 0: a single-quoted argument that contains ``$`` is double-quoted (the shell expands it);
      flavor 1: the first closing single quote (bash) or the first ``{`` (pwsh) is dropped; flavor 2: a stray quote is appended.

    The caller must run the result: whether it really fails, and with which stderr, is decided by the shell.
    """
    if kind == "wrong_path":
        tops = sorted({p.split("/")[0] for p in task.files}, key=len, reverse=True)
        for name in tops:
            match = re.search(r"(?<![\w./-])" + re.escape(name) + r"(?![\w-])", script)
            if match and len(name) > 3:
                cut = len(name) // 2
                typo = name[:cut] + name[cut + 1:]
                if typo not in tops:
                    return script[: match.start()] + typo + script[match.end():]
        return None
    if kind == "wrong_flag":
        names = _BASH_COMMANDS if shell == "bash" else _PWSH_COMMANDS
        flag = " --no-such-option" if shell == "bash" else " -NoSuchParam"
        match = re.search(r"(?<![\w-])(" + "|".join(re.escape(n) for n in names) + r")(?![\w-])", script)
        if match is None:
            return None
        return script[: match.end()] + flag + script[match.end():]
    if kind == "quoting":
        if flavor == 0:
            match = re.search(r"'([^'\n]*\$[^'\n]*)'", script)
            return None if match is None else script[: match.start()] + '"' + match.group(1) + '"' + script[match.end():]
        if flavor == 1:
            if shell == "bash":
                match = re.search(r"'[^'\n]*'", script)
                return None if match is None else script[: match.end() - 1] + script[match.end():]
            index = script.find("{")
            return None if index < 0 else script[:index] + script[index + 1:]
        first, _, rest = script.partition("\n")
        return first + " " + ('"' if shell == "bash" else "'") + "oops" + ("\n" + rest if rest else "")
    raise KeyError(kind)
