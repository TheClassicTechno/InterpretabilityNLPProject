import unittest
from scripts.sequence_strata import intervals


class TestStrata(unittest.TestCase):
    def test_constant(self):
        r = intervals([3,3], [1,2], ["numerals","letters"])
        self.assertEqual(r["numerals"]["contrast"], [2,2,2])
        self.assertEqual(r["other"]["contrast"], [1,1,1])

    def test_incomplete(self):
        for x in ([], ["numerals"], ["numerals"]*2):
            with self.assertRaises(ValueError):
                intervals([3], [1,2], x)
