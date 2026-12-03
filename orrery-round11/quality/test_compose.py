"""CPU numerical checks against dense SVD and equivalent factor gauges."""
import unittest
import torch
from compose import compose


class CompositionTests(unittest.TestCase):
    def test_optimal_truncation_and_gauge(self):
        torch.set_num_threads(2);torch.manual_seed(1110319)
        def factors():return {'layer.lora_A':torch.randn(8,47),'layer.lora_B':torch.randn(31,8)}
        a,b,original=factors(),factors(),factors();result,receipt=compose(a,b,original,.5)
        dense=lambda state:state['layer.lora_B'].double()@state['layer.lora_A'].double()
        target=dense(a)+.5*(dense(b)-dense(original));singular=torch.linalg.svdvals(target);optimal=float(singular[8:].square().sum())
        actual=float((target-dense(result)).square().sum());self.assertAlmostEqual(actual/optimal,1.,places=5)
        self.assertAlmostEqual(receipt['discarded_frobenius_squared']/optimal,1.,places=8)
        gauge=torch.eye(8)+torch.randn(8,8)*.1
        altered={'layer.lora_A':gauge@a['layer.lora_A'],'layer.lora_B':a['layer.lora_B']@torch.linalg.inv(gauge)}
        same,_=compose(altered,b,original,.5);self.assertLess(float((dense(result)-dense(same)).norm()/dense(result).norm()),1e-5)
    def test_zero_delta_preserves_effective_rank8(self):
        torch.manual_seed(11);a={'layer.lora_A':torch.randn(8,23),'layer.lora_B':torch.randn(29,8)};result,receipt=compose(a,a,a,.5)
        target=a['layer.lora_B']@a['layer.lora_A'];actual=result['layer.lora_B']@result['layer.lora_A'];self.assertTrue(torch.allclose(target,actual,atol=1e-5,rtol=1e-5));self.assertLess(receipt['discarded_fraction'],1e-20)


if __name__=='__main__':unittest.main()
