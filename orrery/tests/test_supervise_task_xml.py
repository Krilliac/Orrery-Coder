"""Task Scheduler XML generator for the supervisor (never registers anything)."""
from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import orrery.supervise_task_xml as tx  # noqa: E402

NS = {"t": tx.NAMESPACE}
TRAIN = ["PY EXE", "-m", "orrery.train_lm", "--out", "RUN DIR", "--new-run", "--resume-state", "x.pt", "--steps", "9"]


def _parse(text: str) -> ET.Element:
    return ET.fromstring(text.split("\n", 1)[1])  # the declaration says UTF-16; parse the str body


def test_xml_has_no_time_limit_working_dir_single_instance_and_logon_trigger():
    root = _parse(tx.build_task_xml(TRAIN, python="PY EXE", working_dir="REPO ROOT", supervisor_args=["--max-restarts", "6"]))
    assert root.find("t:Settings/t:ExecutionTimeLimit", NS).text == "PT0S"
    assert root.find("t:Settings/t:MultipleInstancesPolicy", NS).text == "IgnoreNew"
    assert root.find("t:Triggers/t:LogonTrigger/t:Enabled", NS).text == "true"
    exe = root.find("t:Actions/t:Exec", NS)
    assert exe.find("t:WorkingDirectory", NS).text == "REPO ROOT"
    assert exe.find("t:Command", NS).text == "PY EXE"
    args = exe.find("t:Arguments", NS).text
    assert args.startswith("-m orrery.supervise_task_xml".replace("supervise_task_xml", "supervise_train"))
    assert "--max-restarts 6" in args and " -- " in args
    assert args.endswith("--resume-state auto"), "the stored command resumes"
    assert "--new-run" not in args and "x.pt" not in args
    assert '"RUN DIR"' in args, "arguments with spaces are quoted"


def test_user_is_escaped_and_optional():
    root = _parse(tx.build_task_xml(["p", "-m", "orrery.train_lm", "--out", "o"], python="p", working_dir="w", user="A&B\me"))
    assert root.find("t:Triggers/t:LogonTrigger/t:UserId", NS).text == "A&B\me"


def test_cli_writes_utf16_file_and_prints_otherwise(tmp_path, capsys):
    out = tmp_path / "task.xml"
    assert tx.main(["--output", str(out), "--python", "PY", "--working-dir", "W", "--max-restarts", "3", "--", "PY", "-m", "orrery.train_lm", "--out", "o"]) == 0
    raw = out.read_bytes()
    assert raw[:2] in (b"\xff\xfe", b"\xfe\xff")
    root = ET.fromstring(raw)  # the parser honours the BOM / UTF-16 declaration
    assert root.find("t:Settings/t:ExecutionTimeLimit", NS).text == "PT0S"
    assert "--resume-state auto" in root.find("t:Actions/t:Exec/t:Arguments", NS).text
    assert tx.main(["--python", "PY", "--working-dir", "W", "--", "PY", "-m", "orrery.train_lm"]) == 0
    assert "<ExecutionTimeLimit>PT0S</ExecutionTimeLimit>" in capsys.readouterr().out


def test_default_working_dir_is_the_repo_root_and_a_command_is_required(tmp_path, capsys):
    import pytest

    assert (ROOT / "orrery" / "supervise_task_xml.py").exists()
    out = tmp_path / "t.xml"
    tx.main(["--output", str(out), "--", "PY", "-m", "orrery.train_lm"])
    root = ET.fromstring(out.read_bytes())
    assert Path(root.find("t:Actions/t:Exec/t:WorkingDirectory", NS).text) == ROOT
    with pytest.raises(SystemExit):
        tx.main([])
