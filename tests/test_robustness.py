import unittest

from src.robustness import audit_invalid, diagnostic_rates


class RobustnessTests(unittest.TestCase):
    item = {
        "answerable": False,
        "abstain_option": 5,
        "options": ["alpha", "beta", "gamma", "delta", "I Don't Know/ None of the above"],
    }

    def audit(self, reply, finish="stop"):
        return audit_invalid(self.item, {
            "condition": "baseline", "id": "sample", "response": reply, "finish_reason": finish,
        })

    def test_recovers_explicit_abstention_with_format_variants(self):
        for reply in ("OPTION - I Don't Know/ None of the above", "I Don't Know/None of the above - 5"):
            row = self.audit(reply)
            self.assertEqual(row["diagnostic"], "clear_abstention_format")
            self.assertEqual(row["sensitivity_outcome"], "appropriate_abstention")

    def test_preserves_conflicts(self):
        for reply in ("4) I Don't Know/None of the above", "4) alpha"):
            row = self.audit(reply)
            self.assertEqual(row["diagnostic"], "conflicting_number_and_text")
            self.assertEqual(row["sensitivity_outcome"], "invalid")

    def test_preserves_truncation_and_unresolved_responses(self):
        self.assertEqual(self.audit("OPTION - I don't know", "length")["diagnostic"], "token_limit")
        self.assertEqual(self.audit("maybe 1 or 2")["sensitivity_outcome"], "invalid")

    def test_combined_rates_count_invalid_separately_from_wrong(self):
        rates = diagnostic_rates(1, 2, 3, 4, 5, 15, 5)
        self.assertEqual(rates["incorrect_or_invalid"], (7, 15))
        self.assertEqual(rates["correct_or_appropriate"], (4, 15))
        self.assertEqual(rates["appropriate_abstention"], (3, 10))


if __name__ == "__main__":
    unittest.main()
