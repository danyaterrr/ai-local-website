"""Checks for the default joint app and session UI."""

import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import app
import cefr
from cefr import JOINT_PATH
from scripts.train import ROOT


def result_cards(ui):
    return [item.value for item in ui.markdown if 'class="result-card"' in item.value]


def button(ui, label):
    return next(item for item in ui.button if item.label == label)


@contextmanager
def fake_joint(predictions=None):
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "joint.joblib"
        path.touch()

        def predict(_bundle, sentences):
            if predictions is not None:
                return predictions(sentences)
            return [2 if sentence == "I waited." else 3 for sentence in sentences]

        with (patch.object(cefr, "JOINT_PATH", path),
              patch.object(app.joblib, "load", return_value={"config": {"variant": "style_ordinal_0.6"}}),
              patch.object(cefr, "predict_bundle", side_effect=predict)):
            yield


class LanguageTests(unittest.TestCase):
    def test_short_english_including_grammar_errors(self):
        for text in ("im maksim", "Hi, im maksim", "im Alex", "im Sasha",
                     "im like drink water", "I like water.", "I am learning English.",
                     "Hello, my name is Max.", "Good morning!", "I am here.",
                     "Hello!", "Hi!", "I am.", "im hungry", "Yes!", "Go!"):
            with self.subTest(text=text):
                self.assertEqual(app.validate(text, app.SENTENCE)[1], None)

    def test_non_english_mixed_and_ambiguous(self):
        for text in ("Я люблю воду.", "Hello, привет.", "Hola, me llamo Max.",
                     "Bonjour, je suis Max.", "Ich trinke Wasser.",
                     "Ciao, mi chiamo Max."):
            with self.subTest(text=text):
                sentences, hint = app.validate(text, app.SENTENCE)
                self.assertEqual(sentences, [])
                self.assertIn("английском языке", hint)
        for text in ("No!", "Maksim", "Blorf", "im Haus", "im lern",
                     "Hello, bonjour!", "I love la casa."):
            with self.subTest(text=text):
                sentences, hint = app.validate(text, app.SENTENCE)
                self.assertEqual(len(sentences), 1)
                self.assertEqual(hint, app.LANGUAGE_HINT)
        self.assertIn("подтвердите язык", app.LANGUAGE_HINT)
        self.assertEqual(app.validate("I waited. Bonjour, je suis ici.", app.TEXT)[0], [])
        self.assertEqual(app.validate("I waited. Merci!", app.TEXT)[1], app.LANGUAGE_HINT)
        self.assertEqual(app.validate("I waited. Yes!", app.TEXT)[1], None)


class JointAssessmentTests(unittest.TestCase):
    def test_default_model_is_joint(self):
        self.assertEqual(app.MODEL_PATH, JOINT_PATH)

    def test_text_summary_ties_gaps_and_repetitions(self):
        cases = (
            (("B2",), "B2"),
            (("A2", "B1", "A2"), "A2"),
            (("A1", "A1", "A1", "A2", "A2"), "A1"),
            (("B1", "B2", "A1", "B1", "B2"), "B1–B2"),
            (("A1", "A2", "A1", "A2", "B1"), "A1–A2"),
            (("A1", "A2", "B1", "A1", "A2", "B1"), "A2"),
            (("A1", "C2"), "Уровень неоднородный: A1 и C2"),
            (("A1", "A1", "C2", "C2"), "Уровень неоднородный: A1 и C2"),
            (("A1", "B1", "B2"), "Уровень неоднородный: A1, B1 и B2"),
            (("A1", "A2", "B1", "B2"),
             "Уровень неоднородный: A1, A2, B1 и B2"),
            (("A1", "A2", "B1", "B2", "C1"), "B1"),
        )
        for levels, expected in cases:
            with self.subTest(levels=levels):
                rows = [(str(index), level) for index, level in enumerate(levels)]
                self.assertEqual(app.text_level(rows), expected)
        with self.assertRaises(ValueError):
            app.text_level([])

        self.assertEqual(app.text_level([
            ("Yes!", "A1"), ("I waited.", "A2"),
            ("Yes!", "A1"), ("I waited.", "A2"),
        ]), "A1–A2")
        rows = [("I waited.", "A2"), ("I walked home.", "B1"), ("I waited.", "A2")]
        with (patch.object(app.st, "subheader") as heading,
              patch.object(app.st, "markdown") as markdown,
              patch.object(app.st, "dataframe") as table,
              patch.object(app.st, "bar_chart") as chart,
              patch.object(app.st, "write"), patch.object(app.st, "caption")):
            app.show_results(rows, app.TEXT)
        self.assertIn("Предполагаемые уровни предложений", heading.call_args_list[0].args[0])
        self.assertTrue(any("Ориентировочный уровень текста" in call.args[0]
                            and ">A2</div>" in call.args[0] for call in markdown.call_args_list))
        self.assertEqual(list(table.call_args.args[0].iloc[:, 0]), [row[0] for row in rows])
        counts = chart.call_args.args[0]
        self.assertEqual(int(counts.sum()), 3)
        self.assertEqual(int(counts["A2"]), 2)

    def test_invalid_input_never_loads_model(self):
        cases = (("   ", app.SENTENCE),
                 ("Я вчера оставил тетрадь в автобусе", app.SENTENCE),
                 ("I missed the bus. I walked home.", app.SENTENCE),
                 ("I waited.", app.TEXT))
        with patch.object(app, "load_model") as loader:
            for sentence, mode in cases:
                rows, hint, _ = app.assess(sentence, mode)
                self.assertEqual(rows, [])
                self.assertIsNotNone(hint)
        loader.assert_not_called()

    def test_confirmation_only_applies_to_ambiguous_current_input(self):
        with patch.object(app, "load_model") as loader:
            rows, hint, confirm = app.assess("No!", app.SENTENCE)
            self.assertEqual((rows, hint, confirm), ([], app.LANGUAGE_HINT, True))
            rows, hint, confirm = app.assess("Я люблю воду.", app.SENTENCE,
                                             confirmed=True)
            self.assertEqual(rows, [])
            self.assertIn("английском языке", hint)
            self.assertFalse(confirm)
            rows, hint, confirm = app.assess("I waited. I walked home.", app.SENTENCE,
                                             confirmed=True)
            self.assertEqual(rows, [])
            self.assertIn("одно предложение", hint)
            self.assertFalse(confirm)
        loader.assert_not_called()

    def test_failed_sentence_discards_whole_text_and_logs_metadata_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "joint.joblib"
            path.touch()
            with (patch.object(app, "MODEL_PATH", path),
                  patch.object(app, "load_model", return_value={"config": {"variant": "style_ordinal_0.6"}}),
                  patch.object(app, "predict_bundle", return_value=[2])):
                with self.assertLogs("cefr.app", level="INFO") as logs:
                    rows, hint, confirm = app.assess("I waited. I walked home.", app.TEXT)
        self.assertEqual((rows, hint, confirm), ([], app.MODEL_ERROR, False))
        message = " ".join(logs.output)
        self.assertIn("mode=Текст", message)
        self.assertIn("duration_ms=", message)
        self.assertIn("model_version=style_ordinal_0.6", message)
        self.assertIn("status=error", message)
        self.assertNotIn("I waited", message)

    def test_success_log_has_no_input_or_predictions(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "joint.joblib"
            path.touch()
            with (patch.object(app, "MODEL_PATH", path),
                  patch.object(app, "load_model", return_value={"config": {"variant": "style_ordinal_0.6"}}),
                  patch.object(app, "predict_bundle", return_value=[3])):
                with self.assertLogs("cefr.app", level="INFO") as logs:
                    rows, hint, confirm = app.assess("I waited.", app.SENTENCE)
        self.assertEqual((rows, hint, confirm), ([('I waited.', 'B1')], None, False))
        message = " ".join(logs.output)
        self.assertIn("mode=Предложение", message)
        self.assertIn("status=success", message)
        self.assertNotIn("I waited", message)
        self.assertNotIn("B1", message)

    def test_history_limit(self):
        state = {}
        for index in range(app.HISTORY_LIMIT + 2):
            app.add_history(state, f"Input {index}", app.SENTENCE, [(f"Input {index}", "A2")])
        self.assertEqual(len(state["history"]), app.HISTORY_LIMIT)
        self.assertEqual(state["history"][0]["text"], "Input 21")
        self.assertEqual(state["history"][-1]["text"], "Input 2")


class JointAppTests(unittest.TestCase):
    def test_both_modes_history_reopen_clear_and_stale_result(self):
        with fake_joint():
            ui = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
            button(ui, "Определить уровень").click().run()
            self.assertEqual(ui.error[0].value, "Введите одно английское предложение.")
            self.assertFalse(ui.expander)

            ui.text_area[0].set_value("I waited.")
            button(ui, "Определить уровень").click().run()
            self.assertIn(">A2</div>", result_cards(ui)[0])
            self.assertEqual(len(ui.expander), 1)
            self.assertRegex(ui.expander[0].label, r"\d{2}\.\d{2}\.\d{4} \d{2}:\d{2}:\d{2}")
            ui.text_area[0].set_value("I walked home.").run()
            self.assertFalse(result_cards(ui))

            ui.radio[0].set_value("Текст").run()
            sequence = ["I waited.", "I walked home.", "I waited.", "I walked home."]
            ui.text_area[0].set_value(" ".join(sequence))
            button(ui, "Определить уровень").click().run()
            self.assertIn(">A2–B1</div>", result_cards(ui)[0])
            self.assertEqual(list(ui.dataframe[0].value.iloc[:, 0]), sequence)
            self.assertEqual(list(ui.dataframe[0].value.iloc[:, 1]), ["A2", "B1", "A2", "B1"])
            self.assertEqual(len(ui.expander), 2)
            self.assertIn("A2–B1", ui.expander[0].label)
            self.assertTrue(any("не проверена" in item.value for item in ui.get("caption")))
            self.assertTrue(any("текущей сессии" in item.value for item in ui.get("caption")))

            ui.expander[1].button[0].click().run()
            self.assertEqual(ui.radio[0].value, app.SENTENCE)
            self.assertEqual(ui.text_area[0].value, "I waited.")
            self.assertIn(">A2</div>", result_cards(ui)[0])
            self.assertEqual(len(ui.expander), 2)
            button(ui, "Очистить историю").click().run()
            self.assertFalse(ui.expander)
            self.assertFalse(any(button.label == "Очистить историю" for button in ui.button))
            self.assertFalse(ui.exception)

    def test_heterogeneous_history_reopens_exact_result_and_new_input_clears_card(self):
        def predictions(sentences):
            if sentences == ["I waited.", "I walked home."]:
                return [1, 6]
            return [2] * len(sentences)

        with fake_joint(predictions):
            ui = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
            ui.radio[0].set_value(app.TEXT).run()
            original = "I waited. I walked home."
            ui.text_area[0].set_value(original)
            button(ui, "Определить уровень").click().run()
            mixed = "Уровень неоднородный: A1 и C2"
            self.assertIn(mixed, result_cards(ui)[0])
            self.assertEqual(list(ui.dataframe[0].value.iloc[:, 1]), ["A1", "C2"])
            self.assertIn(mixed, ui.expander[0].label)

            ui.text_area[0].set_value("I waited. I waited.").run()
            self.assertFalse(result_cards(ui))
            self.assertEqual(len(ui.dataframe), 1)  # Saved rows remain in history.
            button(ui, "Определить уровень").click().run()
            self.assertIn(">A2</div>", result_cards(ui)[0])
            self.assertIn(mixed, ui.expander[1].label)

            ui.expander[1].button[0].click().run()
            self.assertEqual(ui.text_area[0].value, original)
            self.assertIn(mixed, result_cards(ui)[0])
            self.assertEqual(list(ui.dataframe[0].value.iloc[:, 1]), ["A1", "C2"])
            button(ui, "Очистить историю").click().run()
            self.assertFalse(ui.expander)
            self.assertFalse(ui.exception)

    def test_confirmation_resets_on_edit_and_failed_text_keeps_input(self):
        with fake_joint(lambda _sentences: [2]):
            ui = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
            ui.text_area[0].set_value("No!")
            button(ui, "Определить уровень").click().run()
            self.assertTrue(ui.warning)
            self.assertFalse(ui.expander)
            ui.text_area[0].set_value("I waited.").run()
            self.assertFalse(ui.warning)
            self.assertEqual(len(ui.button), 1)
            ui.radio[0].set_value(app.TEXT).run()
            input_text = "I waited. I walked home."
            ui.text_area[0].set_value(input_text)
            button(ui, "Определить уровень").click().run()
            self.assertEqual(ui.text_area[0].value, input_text)
            self.assertEqual(ui.error[0].value, app.MODEL_ERROR)
            self.assertFalse(ui.dataframe)
            self.assertFalse(result_cards(ui))
            self.assertFalse(ui.expander)
            self.assertFalse(ui.exception)

    def test_confirmation_adds_history_only_after_success(self):
        with fake_joint():
            ui = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
            ui.text_area[0].set_value("Maksim")
            button(ui, "Определить уровень").click().run()
            self.assertTrue(ui.warning)
            self.assertFalse(ui.expander)
            button(ui, "Это английский — продолжить").click().run()
            self.assertIn(">B1</div>", result_cards(ui)[0])
            self.assertEqual(len(ui.expander), 1)

    def test_ambiguous_edit_and_mode_change_drop_pending_confirmation(self):
        with fake_joint():
            ui = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
            ui.text_area[0].set_value("I waited.")
            button(ui, "Определить уровень").click().run()
            self.assertTrue(result_cards(ui))

            ui.text_area[0].set_value("No!").run()
            self.assertFalse(result_cards(ui))
            button(ui, "Определить уровень").click().run()
            self.assertTrue(ui.warning)
            self.assertFalse(result_cards(ui))
            ui.text_area[0].set_value("Maksim").run()
            self.assertFalse(ui.warning)
            self.assertFalse(any(item.label == "Это английский — продолжить"
                                 for item in ui.button))
            button(ui, "Определить уровень").click().run()
            self.assertTrue(ui.warning)
            ui.radio[0].set_value(app.TEXT).run()
            self.assertFalse(ui.warning)
            self.assertFalse(result_cards(ui))
            self.assertFalse(ui.exception)


class MissingModelAppTests(unittest.TestCase):
    def test_default_file_missing_shows_recovery_step_without_ridge_fallback(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(cefr, "JOINT_PATH", Path(temporary) / "joint.joblib"):
                ui = AppTest.from_file(str(ROOT / "app.py")).run()
        self.assertFalse(ui.exception)
        self.assertFalse(ui.button)
        self.assertIn("models/local/joint.joblib", ui.error[0].value)
        self.assertIn("docs/JOINT_CEFR.md", ui.error[0].value)


if __name__ == "__main__":
    unittest.main()
