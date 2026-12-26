"""Run against the saved candidate, including the actual language detector."""
import sys
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from cefr import JOINT_PATH, LEVELS
from train import ROOT


@unittest.skipUnless(JOINT_PATH.is_file(), "Build the joint candidate first")
class JointAppTests(unittest.TestCase):
    def test_short_sentences_and_repeats(self):
        with patch.object(sys, "argv", ["app.py", "--joint"]):
            ui = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()

            def submit(value):
                ui.text_area[0].set_value(value)
                ui.button[0].click().run()
                if len(ui.button) == 2:
                    ui.button[1].click().run()
                self.assertFalse(ui.exception)
                self.assertFalse(ui.error)

            singles = {}
            for text in ("Yes!", "I waited.", "I left my notebook on the bus yesterday."):
                submit(text)
                level = ui.subheader[0].value.split()[-1]
                self.assertIn(level, LEVELS)
                singles[text] = level
            ui.radio[0].set_value("Текст").run()
            sequence = ["I waited.", "I left my notebook on the bus yesterday.", "Yes!", "I waited."]
            submit(" ".join(sequence))
            table = ui.dataframe[0].value
            self.assertEqual(list(table.iloc[:, 0]), sequence)
            self.assertEqual(list(table.iloc[:, 1]), [singles[s] for s in sequence])
            self.assertIn("4", ui.subheader[-1].value)
            ui.text_area[0].set_value("   ")
            ui.button[0].click().run()
            self.assertTrue(ui.error)
            self.assertFalse(ui.dataframe)
