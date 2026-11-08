import unittest
from collections import Counter

from scripts.build_regression_splits import assign


class RegressionSplitTests(unittest.TestCase):
    def test_identity_groups_are_indivisible_deterministic_and_status_balanced(self):
        groups={str(i):Counter({"requests":2,"class:A":2,"status:"+("ATIVO" if i%2 else "BLOQUEADO"):2}) for i in range(8)}
        first=assign(groups)
        self.assertEqual(first,assign(groups))
        self.assertEqual(set(first.values()),{"dev","test"})
        for status in ("ATIVO","BLOQUEADO"):
            counts={split:sum(groups[key].get("status:"+status,0) for key in groups if first[key]==split) for split in ("dev","test")}
            self.assertEqual(counts["dev"],counts["test"])
