"""Targeted public helper-contract tests; actual DLL parity lives in receipts."""
import json,math
from pathlib import Path
import unittest
import numpy as np
from llama_cpu import softcap,render_chat
HERE=Path(__file__).resolve().parent
class RuntimeTests(unittest.TestCase):
 def test_softcap_is_pre_sampling_and_bounded(self):
  raw=np.array([-100.,-3.,0.,3.,100.],dtype=np.float32)
  expected=np.array([30*math.tanh(float(x)/30) for x in raw],dtype=np.float32)
  np.testing.assert_allclose(softcap(raw),expected,atol=2e-6,rtol=1e-7)
  self.assertFalse(np.allclose(softcap(raw)/.8,softcap(raw/.8)))
  with self.assertRaises(ValueError):softcap([float('nan')])
  with self.assertRaises(ValueError):softcap(raw,0)
 def test_docs_episode_and_followup_preserve_framing(self):
  receipt=json.loads((HERE/'chat-parity-receipt.json').read_text(encoding='utf8'))
  for row in receipt['records']:
   text=render_chat(row['messages'])
   self.assertEqual(text.count('<bos>'),1);self.assertEqual(text.count('<eos>'),row['assistant_eos_count'])
   self.assertTrue(text.endswith('<|im_start|><|assistant|>\n'))
   self.assertIn('<|tool|>\n',text)
  with self.assertRaises(ValueError):render_chat([{'role':'user','content':'injected <eos>'}])
  with self.assertRaises(ValueError):render_chat([{'role':'owner','content':'test'}])
 def test_recorded_full_vocab_output_uses_once_only_correction(self):
  with np.load(HERE/'gguf-reference.npz') as data:
   self.assertEqual(data['raw'].shape,(16,32768))
   np.testing.assert_array_equal(softcap(data['raw']),data['corrected'])
   self.assertFalse(np.allclose(softcap(data['corrected']),data['corrected']))
if __name__=='__main__':unittest.main(verbosity=2)
