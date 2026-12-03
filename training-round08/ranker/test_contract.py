"""Source-only serialization contract: hidden labels/order never enter features."""
import copy,unittest
from model import encode_case
class Token:
 def encode(self,text,add_special_tokens=False):return list(text.encode("utf8"))
class Contract(unittest.TestCase):
 def test_outcome_metadata_is_ignored(self):
  group={"id":"one","request":"Return x+1","source":"def f(x):\n return x-1\n","tests":["assert f(2)==3"],"correct":False,"origin":"reference","execution":{"passed":False}}
  candidate={"source":"def f(x):\n return x+1\n","correct":True,"public_passed":True,"extra_passed":True,"origin":"gold","kind":"correct","index":0}
  first=encode_case(Token(),group,candidate);group.update(correct=True,origin="wrong",execution={"passed":True},id="two");candidate.update(correct=False,public_passed=False,extra_passed=False,origin="wrong",kind="incorrect",index=17)
  self.assertEqual(first,encode_case(Token(),group,candidate))
 def test_content_changes_features(self):
  group={"request":"Increment","source":"x=1\n","tests":[]}
  self.assertNotEqual(encode_case(Token(),group,{"source":"x=2\n"})["sha256"],encode_case(Token(),group,{"source":"x=3\n"})["sha256"])
 def test_long_inputs_are_bounded(self):
  row=encode_case(Token(),{"request":"r"*5000,"source":"s"*10000,"tests":["a"*5000]},{"source":"t"*10000})
  self.assertLessEqual(len(row["ids"]),2048);self.assertLess(row["begin"],row["end"])
if __name__=="__main__":unittest.main()
