"""Author the private round-04 confirmation fixtures, outside all training paths."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent


def task(n, prompt, path, source, contract, public, hidden, old, new, brittle, *, extras=None):
    documentation = "docs/contract.txt"
    files = {path: source, documentation: contract + "\n", **(extras or {})}
    files["tests/test_public.py"] = "# Candidate definitions are supplied by the trusted WASI runner.\n" + "\n".join(public) + "\n"
    assert source.count(old) == 1
    return dict(id=f"round04-confirm-{n:02d}", prompt=prompt, candidate_path=path,
                sandbox_files=files, public_tests=public, hidden_tests=hidden,
                mutable_paths=[path], dialect=("powershell", "bash", "sh")[(n-1) % 3],
                reference_edits=[[path, old, new]], docs=[documentation],
                brittle_source=brittle)


def records():
    return [
        task(1, "The payload reader leaves part of the trailer in the returned payload. Inspect the local contract and repair unwrap_record.",
             "records/envelope.py", "def unwrap_record(value, opening, closing):\n    if not value.startswith(opening) or not value.endswith(closing):\n        return None\n    return value[len(opening):-len(opening)]\n",
             "opening and closing are nonempty strings. A matching record consists of opening, an arbitrary payload, and closing. Return the exact payload, including whitespace, or None if either marker is absent. Inputs have room for both markers; matching markers may have different lengths.",
             ["assert unwrap_record('<<abc!', '<<', '!') == 'abc'", "assert unwrap_record('wrong!', '<<', '!') is None"],
             ["assert unwrap_record('[ xy END', '[', 'END') == ' xy '", "assert unwrap_record('((done))', '((', '))') == 'done'", "assert unwrap_record('<>', '<', '>') == ''"],
             "value[len(opening):-len(opening)]", "value[len(opening):-len(closing)]",
             "def unwrap_record(value, opening, closing):\n    return 'abc' if value == '<<abc!' else None\n"),
        task(2, "A batch exporter silently skips records between pages. Read the repository contract, reproduce the public failure and fix batches.",
             "export/batches.py", "def batches(records, width):\n    return [records[start:start + width] for start in range(0, len(records), width + 1)]\n",
             "width is a positive integer. Return consecutive list slices with at most width records each. Preserve every input record, its order and repetitions. An empty input produces no batches. Do not modify the input.",
             ["assert batches([3, 4, 5], 2) == [[3, 4], [5]]", "assert batches([], 2) == []"],
             ["assert batches([1, 2, 3, 4, 5], 1) == [[1], [2], [3], [4], [5]]", "assert batches([7, 7, 8, 7], 3) == [[7, 7, 8], [7]]", "assert batches([2, 4], 9) == [[2, 4]]"],
             "width + 1)", "width)",
             "def batches(records, width):\n    return [[3, 4], [5]] if records else []\n"),
        task(3, "The sensor report counts missing readings in its average. Check the policy and correct average_reading.",
             "sensors/summary.py", "def average_reading(values):\n    present = [value for value in values if value is not None]\n    return sum(present) / len(values) if present else None\n",
             "A reading is a number or None. None means missing and is excluded from both sum and count. Zero and negative numbers are valid readings. Return None when no readings remain. Preserve the original sequence.",
             ["assert average_reading([None, 2, 4]) == 3", "assert average_reading([None]) is None"],
             ["assert average_reading([0, None, 4]) == 2", "assert average_reading([None, -4, -2, None]) == -3", "assert average_reading([]) is None", "assert average_reading([5]) == 5"],
             "sum(present) / len(values)", "sum(present) / len(present)",
             "def average_reading(values):\n    return 3 if values == [None, 2, 4] else None\n"),
        task(4, "Removing several marked rows deletes the wrong rows. Inspect the selection contract and fix without_marked_rows.",
             "tables/remove.py", "def without_marked_rows(values, positions):\n    result = list(values)\n    for position in sorted(set(positions)):\n        if 0 <= position < len(result):\n            result.pop(position)\n    return result\n",
             "positions are zero-based indices into the ORIGINAL values sequence. Drop those original positions. Repeated positions have the same effect as one. Ignore positions below zero or beyond the original end. Preserve all remaining values and the input sequence.",
             ["assert without_marked_rows(['a', 'b', 'c', 'd'], [0, 2]) == ['b', 'd']"],
             ["assert without_marked_rows([9, 8, 7, 6], [1, 1, 3]) == [9, 7]", "assert without_marked_rows([1, 2], [-1, 7]) == [1, 2]", "assert without_marked_rows([], [0]) == []", "assert without_marked_rows([4, 4, 4], [1]) == [4, 4]"],
             "    result = list(values)\n    for position in sorted(set(positions)):\n        if 0 <= position < len(result):\n            result.pop(position)\n    return result", "    marked = set(positions)\n    return [value for position, value in enumerate(values) if position not in marked]",
             "def without_marked_rows(values, positions):\n    return ['b', 'd']\n"),
        task(5, "The proxy chooses a broad route before a more specific configured route. Check routes.json and the contract, then fix route_for.",
             "proxy/router.py", "import json\n\ndef route_for(path):\n    routes = json.loads(FILES['config/routes.json'])\n    for prefix, destination in routes:\n        if path.startswith(prefix):\n            return destination\n    return None\n",
             "Routes are ordered pairs of literal path prefix and destination. Return the destination of the LONGEST matching prefix. Equal length ties preserve the first configured route. Matching is case-sensitive. No match returns None. The config and tests must stay intact.",
             ["assert route_for('/app/admin/users') == 'admin'", "assert route_for('/missing') is None"],
             ["assert route_for('/app/assets/icon') == 'static'", "assert route_for('/app/home') == 'main'", "assert route_for('/APP/admin') is None", "assert route_for('/app/admin') == 'admin'"],
             "for prefix, destination in routes:", "for prefix, destination in sorted(routes, key=lambda entry: len(entry[0]), reverse=True):",
             "def route_for(path):\n    return 'admin' if path == '/app/admin/users' else None\n",
             extras={"config/routes.json": '[["/app/", "main"], ["/app/admin", "admin"], ["/app/assets/", "static"], ["/app/admin", "backup"]]\n'}),
        task(6, "The audit formatter changes the caller's record while choosing output fields. Read the field contract and repair select_fields.",
             "audit/fields.py", "def select_fields(record, names):\n    return {name: record.pop(name) for name in names if name in record}\n",
             "Return a new dict containing requested names that exist in record, in requested order. Values may be None, zero, strings or other objects and must be preserved. The caller's record must remain unchanged. Omit missing names.",
             ["record = {'name': 'Lin', 'code': 4}; assert select_fields(record, ['name']) == {'name': 'Lin'}; assert record == {'name': 'Lin', 'code': 4}"],
             ["record = {'x': None, 'y': 0}; assert select_fields(record, ['y', 'x', 'missing']) == {'y': 0, 'x': None}; assert record == {'x': None, 'y': 0}", "assert select_fields({'a': 1}, []) == {}", "assert list(select_fields({'b': 2, 'a': 1}, ['a', 'b'])) == ['a', 'b']"],
             "record.pop(name)", "record[name]",
             "def select_fields(record, names):\n    return {'name': 'Lin'}\n"),
        task(7, "The compact event display removes recurring events that were separated by another event. Read its display rule and fix compact_events.",
             "display/events.py", "def compact_events(events):\n    result = []\n    for event in events:\n        if event not in result:\n            result.append(event)\n    return result\n",
             "Collapse only consecutive equal events to one entry. A recurrence after a different event must appear again. Events support equality and may be unhashable lists. Preserve order and the original input.",
             ["assert compact_events(['a', 'a', 'b', 'a']) == ['a', 'b', 'a']"],
             ["assert compact_events([[1], [1], [2], [1]]) == [[1], [2], [1]]", "assert compact_events([]) == []", "assert compact_events([0, 0, 0]) == [0]", "assert compact_events(['x', 'y', 'y', 'x', 'x']) == ['x', 'y', 'x']"],
             "event not in result", "not result or event != result[-1]",
             "def compact_events(events):\n    return ['a', 'b', 'a']\n"),
        task(8, "A mixed-unit duration only includes the last component. Read the format note and fix duration_seconds.",
             "scheduler/duration.py", "import re\n\ndef duration_seconds(text):\n    factors = {'h': 3600, 'm': 60, 's': 1}\n    total = 0\n    for amount, unit in re.findall(r'(\\d+)([hms])', text):\n        total = int(amount) * factors[unit]\n    return total\n",
             "Input is an empty string or a concatenation of nonnegative integer amounts followed by h, m or s. Components are well formed and may repeat or occur in any order. Return their sum in seconds. Empty text means zero.",
             ["assert duration_seconds('1h2m') == 3720", "assert duration_seconds('') == 0"],
             ["assert duration_seconds('3m4s2h') == 7384", "assert duration_seconds('1m2m') == 180", "assert duration_seconds('0h5s') == 5", "assert duration_seconds('2s') == 2"],
             "total = int(amount)", "total += int(amount)",
             "def duration_seconds(text):\n    return 3720 if text else 0\n"),
        task(9, "CSV cells follow dict insertion order instead of the export schema. Inspect the configured columns and fix export_rows.",
             "export/csv_rows.py", "import csv\nimport io\nimport json\n\ndef export_rows(rows):\n    columns = json.loads(FILES['config/columns.json'])\n    stream = io.StringIO()\n    writer = csv.writer(stream, lineterminator='\\n')\n    writer.writerow(columns)\n    for row in rows:\n        writer.writerow(row.values())\n    return stream.getvalue()\n",
             "config/columns.json defines exact output order. Write one header, then each row's values in that column order; missing fields use an empty string and extra fields are ignored. Keep standard CSV quoting and a newline after each output line. Preserve rows and config.",
             ["assert export_rows([{'amount': 5, 'item': 'pen'}]) == 'item,amount\\npen,5\\n'"],
             ["assert export_rows([{'item': 'a,b', 'extra': 9}]) == 'item,amount\\n\"a,b\",\\n'", "assert export_rows([]) == 'item,amount\\n'", "assert export_rows([{'amount': 0, 'item': 'x'}, {'amount': -2, 'item': 'y'}]) == 'item,amount\\nx,0\\ny,-2\\n'"],
             "writer.writerow(row.values())", "writer.writerow([row.get(column, '') for column in columns])",
             "def export_rows(rows):\n    return 'item,amount\\npen,5\\n'\n",
             extras={"config/columns.json": '["item", "amount"]\n'}),
        task(10, "The packet preview keeps the wrong low bits. Read the binary field contract and repair field_value.",
             "packets/fields.py", "def field_value(value, width):\n    return value & (1 << width)\n",
             "value is a nonnegative integer and width is a nonnegative integer. Return the integer represented by its lowest width bits. width zero yields zero. Keep values within a field width unchanged, and discard all higher bits.",
             ["assert field_value(13, 3) == 5", "assert field_value(7, 0) == 0"],
             ["assert field_value(6, 4) == 6", "assert field_value(255, 4) == 15", "assert field_value(16, 4) == 0", "assert field_value(0, 5) == 0", "assert field_value(37, 1) == 1"],
             "value & (1 << width)", "value & ((1 << width) - 1)",
             "def field_value(value, width):\n    return 5 if value == 13 else 0\n"),
    ]


if __name__ == '__main__':
    target = HERE/'suite.json'
    if target.exists():
        raise FileExistsError('Suite already exists; preserve its frozen identity')
    data = dict(schema='orrery-private-workspace-confirmation-v1', split='confirmation_only', eligible_for_training=False,
                source='Original fixtures authored for round04 without consulting training records', tasks=records())
    target.write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n', encoding='utf8')
    print('WROTE',len(data['tasks']),hashlib.sha256(target.read_bytes()).hexdigest())
