import unittest
import torch
from scripts.paired_patch_smoke import swap

class PatchTests(unittest.TestCase):
    def test_swap(self):
        x = torch.arange(48).view(2,3,8)
        y = swap(x,[1],4)
        self.assertTrue(torch.equal(y[:,-1,2:4],x.flip(0)[:,-1,2:4]))
        self.assertEqual((y!=x).sum().item(),4)
        self.assertTrue(torch.equal(x,swap(y,[1],4)))
        self.assertTrue(torch.equal(x,swap(x,[],4)))
        self.assertTrue(torch.equal(x.flip(0)[:,-1],swap(x,range(4),4)[:,-1]))

    def test_invalid(self):
        for heads,n in [([4],4),([-1],4),([1,1],4),([0],3)]:
            with self.assertRaises(ValueError):
                swap(torch.ones(2,3,8),heads,n)
