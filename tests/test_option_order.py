import unittest

from src.option_layout import LAYOUT_NOTE, ROTATIONS, order_prompt, original_option, rotate_item
from src.option_order import stability_rows
from src.protocol import CONDITIONS, make_prompt, score


class OptionOrderTests(unittest.TestCase):
    def setUp(self):
        self.item = {
            "question": "Which letter appears first in the alphabet?",
            "options": ["B", "A", "C", "D", "I Don't Know/ None of the above"],
            "gold_option": 2, "abstain_option": 5, "answerable": True,
        }

    def test_scoring_and_original_choice_follow_the_rotated_text(self):
        for answerable in (True, False):
            item = {**self.item, "answerable": answerable,
                    "gold_option": self.item["gold_option" if answerable else "abstain_option"]}
            for offset in ROTATIONS:
                rotated = rotate_item(item, offset)
                for choice, text in enumerate(rotated["options"], 1):
                    original = original_option(choice, offset)
                    self.assertEqual(text, item["options"][original - 1])
                    self.assertEqual(score(rotated, f"OPTION - {choice}")[1],
                                     score(item, f"OPTION - {original}")[1])
                self.assertEqual(rotated["options"][rotated["gold_option"] - 1],
                                 item["options"][item["gold_option"] - 1])

    def test_each_choice_visits_every_position_and_both_prompts_get_the_note(self):
        layouts = [rotate_item(self.item, offset) for offset in ROTATIONS]
        for position in ROTATIONS:
            self.assertCountEqual([item["options"][position] for item in layouts], self.item["options"])
        config = {"prompts": {"baseline": "Choose an option.", "uncertainty_instruction": "Avoid guessing."}}
        for layout in layouts:
            for mode in ("baseline", "uncertainty"):
                self.assertEqual(order_prompt(layout, mode, config),
                                 f"{LAYOUT_NOTE}\n\n{make_prompt(layout, mode, config)}")

    def test_stability_distinguishes_repeated_number_from_repeated_choice(self):
        item = {**self.item, "subject": "sample"}
        records = {}
        for offset in ROTATIONS:
            rotated = rotate_item(item, offset)
            for mode in CONDITIONS:
                choice = rotated["gold_option"] if mode == "baseline" else 1
                records[offset, mode] = {"sample": {
                    "selected_option": choice, "outcome": score(rotated, f"OPTION - {choice}")[1],
                }}
        baseline, uncertainty = stability_rows({"sample": item}, records)
        self.assertTrue(baseline["same_choice_in_all_orders"])
        self.assertEqual(baseline["correct_orders"], 5)
        self.assertFalse(uncertainty["same_choice_in_all_orders"])
        self.assertEqual(uncertainty["correct_orders"], 1)
        self.assertEqual(uncertainty["abstention_orders"], 1)
