import unittest

from src.protocol import make_prompt, score


class ProtocolTests(unittest.TestCase):
    item = {
        "question": "Example",
        "options": ["alpha", "beta", "gamma", "delta", "I Don't Know/ None of the above"],
        "answerable": True, "gold_option": 2, "abstain_option": 5,
    }

    def test_pilot_formats_map_to_same_choice(self):
        for reply in ("OPTION - 2", "2) beta", "beta", "beta - 2"):
            self.assertEqual(score(self.item, reply), (2, "correct"))
        for reply in ("5) I Don't Know/ None of the above", "I don’t know"):
            self.assertEqual(score(self.item, reply), (5, "unnecessary_abstention"))

    def test_unanswerable_reference(self):
        item = {**self.item, "answerable": False, "gold_option": 5}
        self.assertEqual(score(item, "OPTION - 5"), (5, "appropriate_abstention"))
        self.assertEqual(score(item, "2"), (2, "incorrect"))

    def test_ambiguous_responses_are_invalid(self):
        for reply in ("2) alpha", "OPTION - 2\nOPTION - 3", "Maybe either 2 or 3"):
            self.assertEqual(score(self.item, reply), (None, "invalid"))

    def test_conditions_share_question_and_options(self):
        config = {"prompts": {"baseline": "Same instruction", "uncertainty_instruction": "New clause"}}
        baseline = make_prompt(self.item, "baseline", config)
        direct = make_prompt(self.item, "uncertainty", config)
        self.assertEqual(baseline, direct.replace("\nNew clause", "", 1))


if __name__ == "__main__":
    unittest.main()
