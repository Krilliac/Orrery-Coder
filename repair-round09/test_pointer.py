import json
import unittest
from pointer import apply, native, splice, static_order, target_string


class PointerTests(unittest.TestCase):
    def test_complete_round_trip(self):
        source="def total(xs):\n    value = 0\n    value = 0\n    return value\n"
        targets=[
            "def total(xs):\n    value = 0\n    value = 1\n    return value\n",
            source+"# end\n",source.split("    return")[0],source.replace("    value = 0\n","",1),
            source.replace("def total(xs):","def total(values):"),source,""]
        for target in targets:
            with self.subTest(target=target):
                p=json.loads(target_string(splice(source,target)))
                self.assertEqual(apply(source,p),target)
                action=json.loads(native({"source":source,"path":"solution.py"},p,json.dumps))
                if source!=target:
                    a=action["args"];self.assertEqual(source.count(a["old"]),1)
                    self.assertEqual(source.replace(a["old"],a["new"],1),target)
                else:self.assertEqual(action["tool"],"final")

    def test_reject_bad_range(self):
        for p in ({"line":True,"take":0,"put":""},{"line":3,"take":1,"put":"X"},
                  {"line":0,"take":1,"put":""},{"line":1,"take":-1,"put":""}):
            with self.assertRaises(ValueError):apply("one\n",p)

    def test_order_and_eof(self):
        self.assertEqual(set(static_order({"source":"def f():\n    return 1\n","request":"fix f"})),{1,2,3})
        self.assertEqual(apply("hi\n",{"line":2,"take":0,"put":"end\n"}),"hi\nend\n")

if __name__=="__main__":unittest.main()
