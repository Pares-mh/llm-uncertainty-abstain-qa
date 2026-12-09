import unittest

import numpy as np

from src.model_loader import OPTION_GRAMMAR, OPTION_RECORD
from src.structured import check_controls, contrast


class StructuredTests(unittest.TestCase):
    def test_numbered_record_accepts_only_five_exact_strings(self):
        for i in range(1, 6):
            self.assertIsNotNone(OPTION_RECORD.fullmatch(f"OPTION - {i}"))
        for reply in ("5", "OPTION - 0", "OPTION - 6", "OPTION - 3\nOPTION - 5", "OPTION - 2.1"):
            self.assertIsNone(OPTION_RECORD.fullmatch(reply))

    def test_comparison_requires_identical_controls(self):
        recorded = {"weights_sha256": "same-model", "config_sha256": "same-config"}
        check_controls(recorded, {**recorded, "response_grammar": OPTION_GRAMMAR})
        with self.assertRaises(ValueError):
            check_controls(recorded, {**recorded, "weights_sha256": "different",
                                      "response_grammar": OPTION_GRAMMAR})
        with self.assertRaises(ValueError):
            check_controls(recorded, recorded)

    def test_paired_interaction_uses_the_same_draws(self):
        coefficients = {"new_b": 1, "new_a": -1, "old_b": -1, "old_a": 1}
        examples = {"new_b": [.6, .8], "new_a": [.3, .5], "old_b": [.4, .6], "old_a": [.3, .5]}
        estimates = {key: {"metric": np.array(row)} for key, row in examples.items()}
        values = {key: {"metric": {"value": sum(row) / len(row)}} for key, row in examples.items()}
        result = contrast(coefficients, "metric", values, estimates)
        for name in ("delta", "lower_95", "upper_95"):
            self.assertAlmostEqual(result[name], .2)


if __name__ == "__main__":
    unittest.main()
