import copy,unittest
from model import encode_source
class Token:
 def encode(self,text,add_special_tokens=False):return list(text.encode("utf8"))
class Contract(unittest.TestCase):
 def check(self,source,n):
  result=encode_source(Token(),{"request":"Repair the function","source":source,"tests":[]})
  self.assertEqual(result["line_count"],n)
  self.assertEqual({line for window in result["windows"] for line,_ in window["positions"]},set(range(1,n+3)))
  self.assertTrue(all(len(window["ids"])<=2048 for window in result["windows"]))
  self.assertTrue(all(0<=p<len(window["ids"]) for window in result["windows"] for _,p in window["positions"]))
  return result
 def test_original_line_and_eof_indices(self):
  for source,n in (("",0),("a\nb\n",2),("a\n\nb\n",3),("return 1",1),("x\r\ny\r\n",2)):
   with self.subTest(source=source):self.check(source,n)
 def test_long_source_window_coverage(self):
  row=self.check("x=12345678901234567890\n"*300,300);self.assertGreater(len(row["windows"]),1);self.assertEqual(row["clipped_lines"],[])
 def test_long_individual_line_flagged(self):
  row=self.check("x"*5000+"\ny=2\n",2);self.assertEqual(row["clipped_lines"],[1])
 def test_gold_and_outcomes_are_not_features(self):
  row={"request":"Repair","source":"x=1\n","tests":["assert x==2"],"target_lines":[1],"reference":"x=2\n","keep":False,"extra_tests":["SECRET"],"passed":False}
  first=encode_source(Token(),row);row.update(target_lines=[2],reference="x=3\n",keep=True,extra_tests=["OTHER"],passed=True)
  self.assertEqual(first,encode_source(Token(),row))
if __name__=="__main__":unittest.main()
