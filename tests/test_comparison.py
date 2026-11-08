"""Evaluation intervals are clustered; pricing is explicit and dated."""
import unittest

from scripts.compare_runs import grouped_interval
from scripts.api_usage_report import estimate


class ComparisonTests(unittest.TestCase):
    def test_variants_remain_in_the_same_bootstrap_cluster(self):
        rows=[{"grupo_identidade":"A","score":1},{"grupo_identidade":"A","score":1},{"grupo_identidade":"B","score":0}]
        result=grouped_interval(rows,"score",100)
        self.assertEqual(result["groups"],2)
        self.assertEqual(result["queries"],3)
        self.assertAlmostEqual(result["mean"],2/3)
        self.assertEqual(grouped_interval([],"score")["ci95"],None)

    def test_cost_has_no_unknown_model_or_cache_duration_assumption(self):
        prices={"models":{"test":{"input_per_million":2,"output_per_million":10,"cache_read_per_million":0.1}}}
        meta={"model_returned":"test","usage":{"input_tokens":1000,"output_tokens":200}}
        self.assertAlmostEqual(estimate(meta,prices),0.004)
        self.assertIsNone(estimate({**meta,"model_returned":"unknown"},prices))
        self.assertIsNone(estimate({**meta,"usage":{"cache_creation_input_tokens":1}},prices))
