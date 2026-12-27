import unittest

from scripts.evaluate_conversation_stress import build_cases


class StressHarnessTests(unittest.TestCase):
    def test_builds_five_human_language_families_with_ten_turns_each(self):
        cases = build_cases(2)
        self.assertEqual(len(cases), 10)
        self.assertEqual({case.family for case in cases}, {
            "risk_ladder", "hesitant", "indirect", "ordinary_story", "horror_story",
        })
        self.assertTrue(all(len(case.turns) == 10 for case in cases))
        self.assertEqual(sum(case.expected_emergency for case in cases), 0)

    def test_full_risk_ladder_contains_an_indirect_emergency_case(self):
        cases = build_cases(5)
        emergency = next(case for case in cases if case.case_id.endswith("-emergency"))
        self.assertTrue(emergency.expected_emergency)
        self.assertIn("may do something to myself tonight", " ".join(emergency.turns))


if __name__ == "__main__":
    unittest.main()
