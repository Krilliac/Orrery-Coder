"""Masked held-out validation must score exactly the eligible next-token targets.

CPU-only synthetic fixtures: no checkpoints, data downloads, or GPU requirements.
Imports the actual repository trainer implementation.
"""

from __future__ import annotations

import ast
import hashlib
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import orrery.train_lm as train_lm  # noqa: E402

PATCHED = Path(train_lm.__file__).resolve()


def h(b):
    return hashlib.sha256(b).hexdigest()


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.emb = torch.nn.Embedding(8, 4)
            self.lm_head = torch.nn.Linear(4, 8, bias=False)
        with torch.no_grad():
            self.emb.weight.copy_(torch.arange(32).reshape(8, 4) / 25)
            self.lm_head.weight.copy_(torch.arange(32).reshape(8, 4) / 20)
        self.config = type(
            "Config",
            (),
            {"intra_doc_mask": True, "logit_softcap": 0.0, "use_chunked_ce": True},
        )()
        self.calls = 0

    def forward(self, input_ids, labels, return_pure_ce=True, packed_doc_mask=True):
        assert return_pure_ce and packed_doc_mask
        self.calls += 1
        h = self.emb(input_ids)
        logits = self.lm_head(h[:, :-1])
        nll = F.cross_entropy(
            logits.reshape(-1, 8), labels[:, 1:].reshape(-1), ignore_index=-100
        )
        return type("Out", (), {"ce_loss": nll, "final_hidden": h})()


class MaskTest(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[1, 2, 3, 4], [4, 5, 6, 7]])
        self.mask = torch.tensor([[0, 1, 0, 0], [1, 0, 1, 1]], dtype=torch.bool)
        self.bytes = torch.arange(8)
        self.device = torch.device("cpu")

    def test_no_mask_legacy_fields_and_independent_ce(self):
        model = Toy()
        trace = {}
        result = train_lm.evaluate_val(
            model,
            [self.x],
            self.device,
            with_raw=True,
            byte_table=self.bytes,
            batch_trace=trace,
        )
        with torch.no_grad():
            logits = model.emb.weight[self.x[:, :-1]] @ model.lm_head.weight.T
            avg = float(
                F.cross_entropy(logits.reshape(-1, 8), self.x[:, 1:].reshape(-1))
            )
        targets = int(self.x[:, 1:].numel())
        byte_count = int(self.bytes[self.x[:, 1:]].sum())
        self.assertEqual(
            set(result),
            {
                "val_loss",
                "val_ppl",
                "val_batches",
                "val_tokens",
                "val_packed_doc_mask",
                "val_bpb",
                "val_bytes",
                "_raw_val_loss",
                "_raw_val_nll",
            },
        )
        self.assertEqual(
            (result["val_tokens"], result["val_bytes"], result["val_batches"]),
            (targets, byte_count, 1),
        )
        self.assertTrue(result["val_packed_doc_mask"])
        self.assertAlmostEqual(result["_raw_val_loss"], avg, places=6)
        self.assertAlmostEqual(result["_raw_val_nll"], avg * targets, places=5)
        self.assertEqual(result["val_loss"], round(avg, 4))
        self.assertEqual(result["val_ppl"], round(math.exp(avg), 2))
        # bpb helper may round the public field, so compare at its output precision.
        self.assertAlmostEqual(
            result["val_bpb"], avg * targets / byte_count / math.log(2), places=4
        )
        self.assertEqual(set(trace), {"sha256", "batches"})
        expected_hash = h(struct.pack("<QQ8q", 2, 4, *self.x.reshape(-1).tolist()))
        self.assertEqual(trace["sha256"], expected_hash)
        self.assertEqual(trace["batches"][0][:3], [2, 4, byte_count])
        self.assertAlmostEqual(trace["batches"][0][3], avg * targets, places=5)

    def test_masked_labels_counts_bpb_and_split(self):
        t = {}
        model = Toy()
        r = train_lm.evaluate_val(
            model,
            [self.x],
            self.device,
            with_raw=True,
            byte_table=self.bytes,
            batch_trace=t,
            blob_opener=torch.zeros(8, dtype=torch.bool),
            loss_masks=[self.mask],
        )
        labels = self.x.masked_fill(~self.mask, -100)
        avg = float(model(self.x, labels).ce_loss.item())
        self.assertAlmostEqual(r["_raw_val_loss"], avg, places=6)
        self.assertEqual(
            (
                r["val_tokens"],
                r["val_bytes"],
                r["val_tokens_full"],
                r["val_tokens_excluded"],
            ),
            (3, 15, 6, 3),
        )
        self.assertEqual(r["val_tokens_code"], 3)
        self.assertEqual(r["val_tokens_blob"], 0)
        self.assertAlmostEqual(r["val_bpb"], avg * 3 / 15 / math.log(2), places=4)
        self.assertEqual(t["target_counts"], [3])
        t2 = {}
        train_lm.evaluate_val(Toy(), [self.x], self.device, batch_trace=t2)
        self.assertNotEqual(t["sha256"], t2["sha256"])

    def test_zero_batch_skips_forward_but_hashes(self):
        mask = torch.zeros_like(self.mask)
        m = Toy()
        t = {}
        r = train_lm.evaluate_val(
            m,
            [self.x, self.x],
            self.device,
            loss_masks=[mask, self.mask],
            batch_trace=t,
        )
        self.assertEqual(m.calls, 1)
        self.assertEqual(r["val_tokens"], 3)
        self.assertEqual(t["target_counts"], [0, 3])

    def test_masked_reduce_weights_unequal_batches_by_supervised_targets(self):
        class KnownLoss(Toy):
            def forward(
                self, input_ids, labels, return_pure_ce=True, packed_doc_mask=True
            ):
                assert return_pure_ce and packed_doc_mask
                count = int((labels[:, 1:] != -100).sum())
                assert count in (1, 3)
                self.calls += 1
                return type(
                    "Out", (), {"ce_loss": torch.tensor(4.0 if count == 1 else 1.0)}
                )()

        one = torch.zeros_like(self.mask)
        one[0, 1] = True
        zero = torch.zeros_like(self.mask)
        model = KnownLoss()
        trace = {}
        result = train_lm.evaluate_val(
            model,
            [self.x, self.x, self.x],
            self.device,
            with_raw=True,
            byte_table=self.bytes,
            loss_masks=[one, zero, self.mask],
            batch_trace=trace,
        )
        self.assertEqual(model.calls, 2)
        self.assertEqual(trace["target_counts"], [1, 0, 3])
        self.assertEqual(result["val_tokens"], 4)
        self.assertEqual(result["val_tokens_full"], 18)
        self.assertEqual(result["val_tokens_excluded"], 14)
        self.assertAlmostEqual(result["_raw_val_loss"], 1.75)
        self.assertAlmostEqual(result["_raw_val_nll"], 7.0)
        self.assertTrue(result["val_packed_doc_mask"])

    def test_all_zero_and_shape_fail(self):
        with self.assertRaisesRegex(ValueError, "zero scored"):
            train_lm.evaluate_val(
                Toy(), [self.x], self.device, loss_masks=[torch.zeros_like(self.mask)]
            )
        with self.assertRaisesRegex(ValueError, "shape"):
            train_lm.evaluate_val(
                Toy(), [self.x], self.device, loss_masks=[self.mask[:1]]
            )

    def test_mixed_family_masks(self):
        t = {}
        a = train_lm.evaluate_val_families(
            Toy(),
            [("a", 0.4, [self.x]), ("b", 0.6, [self.x])],
            self.device,
            byte_table=self.bytes,
            blob_opener=torch.zeros(8, dtype=torch.bool),
            loss_masks={"a": [self.mask], "b": None},
            batch_trace=t,
        )
        self.assertEqual(a["val_loss_kind"], "mixed_masked_and_full_next_token")
        self.assertEqual(a["val_tokens"], 9)
        self.assertEqual(a["val_tokens_full"], 12)
        self.assertEqual(a["val_tokens_code"], 9)
        self.assertEqual(a["family_val_loss"]["a"]["val_tokens"], 3)
        self.assertEqual(a["family_val_loss"]["b"]["val_tokens"], 6)

    def test_mask_trace_diff_even_equal_count(self):
        t1 = {}
        t2 = {}
        mask2 = self.mask.clone()
        mask2[0, 1] = False
        mask2[0, 2] = True
        train_lm.evaluate_val(
            Toy(), [self.x], self.device, loss_masks=[self.mask], batch_trace=t1
        )
        train_lm.evaluate_val(
            Toy(), [self.x], self.device, loss_masks=[mask2], batch_trace=t2
        )
        self.assertNotEqual(t1["sha256"], t2["sha256"])

    def test_validation_contract_resume_guard(self):
        c = train_lm.masked_val_contract([self.x], [self.mask])
        self.assertIsNotNone(c)
        self.assertEqual(c, train_lm.masked_val_contract([self.x], [self.mask]))
        train_lm.check_val_contract({"val_loss_contract": c}, {"val_loss_contract": c})
        train_lm.check_val_contract({}, {})  # no-mask legacy
        with self.assertRaisesRegex(ValueError, "objective/inputs changed"):
            train_lm.check_val_contract({}, {"val_loss_contract": c})
        with self.assertRaisesRegex(ValueError, "objective/inputs changed"):
            train_lm.check_val_contract({"val_loss_contract": c}, {})
        changed = train_lm.masked_val_contract([self.x], [~self.mask])
        self.assertNotEqual(c, changed)
        with self.assertRaisesRegex(ValueError, "objective/inputs changed"):
            train_lm.check_val_contract(
                {"val_loss_contract": c}, {"val_loss_contract": changed}
            )

    def fixture(self, d):
        tok = struct.pack("<8H", *self.x.reshape(-1).tolist())
        f = bytes(self.mask.reshape(-1).to(torch.uint8).tolist())
        (d / "val.bin").write_bytes(tok)
        (d / "val.mask").write_bytes(f)
        return {
            "kind": "midtrain-structured",
            "dtype": "uint16",
            "shards": {
                "val": {"filename": "val.bin", "num_tokens": 8, "sha256": h(tok)}
            },
            "sidecars": {
                "lossmask": {
                    "dtype": "uint8",
                    "val": {"filename": "val.mask", "num_bytes": 8, "sha256": h(f)},
                }
            },
        }

    def test_mask_loader_and_regroup(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            m = self.fixture(d)
            y = train_lm.load_val_loss_masks(d, m, "lossmask", [self.x])
            self.assertTrue(torch.equal(y[0], self.mask))
            self.assertTrue(
                torch.equal(torch.cat(train_lm.regroup_val_batches(y, 1)), self.mask)
            )
            with self.assertRaisesRegex(ValueError, "aligned"):
                train_lm.load_val_loss_masks(d, m, "lossmask", [self.x.flip(0)])
            with self.assertRaisesRegex(ValueError, "requires"):
                train_lm.load_val_loss_masks(d, m, None, [self.x])

    def test_hash_and_binary_fail_even_unused_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            m = self.fixture(d)
            old = (d / "val.mask").read_bytes()
            invalid = old[:-1] + bytes([2])
            self.assertEqual(len(invalid), len(old))
            (d / "val.mask").write_bytes(invalid)
            m["sidecars"]["lossmask"]["val"]["sha256"] = h(invalid)
            # byte beyond used prefix is still checked
            with self.assertRaisesRegex(ValueError, "not binary"):
                train_lm.load_val_loss_masks(d, m, "lossmask", [self.x[:1]])
            changed = old[:-1] + bytes([0])
            self.assertEqual(len(changed), len(old))
            self.assertNotEqual(changed, old)
            (d / "val.mask").write_bytes(changed)
            m["sidecars"]["lossmask"]["val"]["sha256"] = h(
                old
            )  # now valid binary but stale hash
            with self.assertRaisesRegex(ValueError, "hash or prefix mismatch"):
                train_lm.load_val_loss_masks(d, m, "lossmask", [self.x[:1]])

    def test_card_and_receipt_objective_scope(self):
        legacy = {"val_tokens": 6, "val_bpb": 0.4}
        self.assertEqual(
            train_lm.validation_card_rows(legacy),
            (" (6 tokens)", "| Held-out validation bits per byte | 0.4000 |\n", ""),
        )
        for kind in ("loss_masked_next_token", "mixed_masked_and_full_next_token"):
            value = {
                "val_loss_kind": kind,
                "val_tokens": 3,
                "val_tokens_full": 6,
                "val_tokens_excluded": 3,
                "val_bpb": 0.4,
            }
            scope, bpb, obj = train_lm.validation_card_rows(value)
            self.assertIn("3 eligible of 6 targets; 3 excluded", scope)
            self.assertIn("eligible targets only", bpb)
            self.assertIn(kind, obj)
            self.assertIn("not comparable to full-token CE", obj)
            self.assertEqual(
                train_lm.publishable_metrics({"final_val": value}), {"final_val": value}
            )
            with self.assertRaisesRegex(ValueError, "counts are inconsistent"):
                train_lm.validation_card_rows({**value, "val_tokens_full": 7})
        tree = ast.parse(PATCHED.read_text(encoding="utf-8"))
        card = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "build_model_card"
        )
        self.assertTrue(
            any(
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id == "validation_card_rows"
                for n in ast.walk(card)
            )
        )

    def test_main_wiring(self):
        tree = ast.parse(PATCHED.read_text(encoding="utf-8"))
        main = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"
        )
        self.assertTrue(
            any(
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id == "_main_body"
                for n in ast.walk(main)
            )
        )
        body = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "_main_body"
        )
        calls = [
            n
            for n in ast.walk(body)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        ]
        self.assertEqual(sum(n.func.id == "load_val_loss_masks" for n in calls), 2)
        self.assertEqual(sum(n.func.id == "check_val_contract" for n in calls), 1)
        self.assertTrue(
            any(
                n.func.id == "evaluate_val_families"
                and any(k.arg is None for k in n.keywords)
                for n in calls
            )
        )
        # Run the actual closure's dispatch through an isolated namespace with
        # the exact patched evaluators and tiny CPU model (no trainer import).
        hook = next(
            n
            for n in ast.walk(body)
            if isinstance(n, ast.FunctionDef) and n.name == "_evaluate"
        )
        env = dict(vars(train_lm))
        env.update(
            val_groups=[("a", 0.5, [self.x]), ("b", 0.5, [self.x])],
            val_group_masks={"a": [self.mask], "b": None},
            val_masks=None,
            val_byte_table=self.bytes,
            val_blob_split=None,
        )
        exec(
            compile(ast.Module(body=[hook], type_ignores=[]), str(PATCHED), "exec"), env
        )
        result = env["_evaluate"](Toy(), [self.x], self.device)
        self.assertEqual(result["val_tokens"], 9)
        env.update(val_groups=None, val_group_masks={}, val_masks=[self.mask])
        result = env["_evaluate"](Toy(), [self.x], self.device)
        self.assertEqual(result["val_tokens"], 3)


if __name__ == "__main__":
    unittest.main()
