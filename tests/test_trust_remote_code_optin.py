"""chat.py and the phase-1 smoke script must not execute checkpoint-bundled code unless asked."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def fakes(monkeypatch):
    import transformers
    from orrery.modeling_orrery import OrreryForCausalLM

    calls: dict[str, list] = {"auto_tok": [], "auto_model": [], "fast": [], "orrery": []}
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        staticmethod(lambda *a, **kw: calls["auto_tok"].append(kw) or "auto-tok"))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained",
                        staticmethod(lambda *a, **kw: calls["auto_model"].append(kw) or "auto-model"))
    monkeypatch.setattr(transformers.PreTrainedTokenizerFast, "from_pretrained",
                        staticmethod(lambda *a, **kw: calls["fast"].append(kw) or "fast-tok"))
    monkeypatch.setattr(OrreryForCausalLM, "from_pretrained",
                        staticmethod(lambda *a, **kw: calls["orrery"].append(kw) or "orrery-model"))
    return calls


def test_chat_default_uses_in_package_classes(fakes):
    chat = _load("_chat_under_test", ROOT / "chat.py")
    tok, model = chat.load_checkpoint("ckpt")
    assert (tok, model) == ("fast-tok", "orrery-model")
    assert fakes["auto_tok"] == [] and fakes["auto_model"] == []


def test_chat_remote_code_only_when_opted_in(fakes):
    chat = _load("_chat_under_test2", ROOT / "chat.py")
    chat.load_checkpoint("ckpt", trust_remote_code=True)
    assert fakes["auto_tok"][0]["trust_remote_code"] is True
    assert fakes["auto_model"][0]["trust_remote_code"] is True


def test_chat_cli_flag_defaults_off(monkeypatch, fakes):
    chat = _load("_chat_under_test3", ROOT / "chat.py")
    seen = []

    def _stub(local, trust_remote_code=False, **kw):
        seen.append(trust_remote_code)
        raise RuntimeError("stop")

    monkeypatch.setattr(chat, "load_checkpoint", _stub)
    monkeypatch.setattr(Path, "is_dir", lambda self: True)
    assert chat.main(["dense-214m", "--prompt", "hi"]) == 1
    assert chat.main(["dense-214m", "--prompt", "hi", "--trust-remote-code"]) == 1
    assert seen == [False, True]


def test_smoke_release_reload_default_and_opt_in(fakes):
    smoke = _load("_smoke_under_test", ROOT / "orrery-zero" / "train" / "smoke_orrery_zero_phase1.py")
    assert smoke.load_release_model("rel") == "orrery-model"
    assert fakes["auto_model"] == []
    assert smoke.load_release_model("rel", trust_remote_code=True) == "auto-model"
    assert fakes["auto_model"][0]["trust_remote_code"] is True
