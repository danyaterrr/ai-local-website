import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
from scipy.special import logit

import app
from cefr import JOINT_PATH, predict_bundle
from joint_features import boundary_ranges, predict


class BoundaryRangeTests(unittest.TestCase):
    def ranges(self, probabilities):
        cumulative = 1 - np.cumsum(probabilities, axis=1)[:, :-1]
        cuts = np.array([1.2, .6, .6, .6, 0])
        logits = logit(np.clip(cumulative, 1e-10, 1-1e-10)) + cuts
        return boundary_ranges(logits, cuts)

    def test_adjacent_extremes_and_clear_decision(self):
        self.assertEqual(self.ranges([
            [.48, .46, .02, .02, .01, .01],
            [.01, .01, .02, .02, .46, .48],
            [.75, .2, .02, .01, .01, .01],
            [.36, .05, .39, .1, .05, .05],
            [.17, .18, .19, .18, .16, .12],
        ]), [(1, 2), (5, 6), (1, 1), (3, 3), (3, 3)])

    def test_gap_boundary(self):
        self.assertEqual(self.ranges([[.50, .40, .025, .025, .025, .025]]), [(1, 2)])
        self.assertEqual(self.ranges([[.501, .399, .025, .025, .025, .025]]), [(1, 1)])
        with self.assertRaises(ValueError):
            boundary_ranges([[float('nan')] * 5], [0] * 5)

    def test_summary_history_and_chart_keep_single_labels(self):
        rows = [('One.', 'A1'), ('Two.', 'A2'), ('Three.', 'A1'),
                ('Four.', 'A2'), ('Five.', 'B1')]
        self.assertEqual(app.text_level(rows), 'A1–A2')
        state = {}
        app.add_history(state, 'One. Two. One.', app.TEXT, rows)
        self.assertEqual(state['history'][0]['summary'], 'A1–A2')
        with (patch.object(app.st, 'session_state', state),
              patch.object(app, 'text_level', return_value='C2')):
            app.reopen_history(state['history'][0])
        self.assertEqual(state['result'][0], rows)
        self.assertEqual(state['summary'], 'A1–A2')
        with (patch.object(app.st, 'markdown') as markdown,
              patch.object(app.st, 'caption'),
              patch.object(app.st, 'subheader'), patch.object(app.st, 'dataframe'),
              patch.object(app.st, 'write'), patch.object(app.st, 'bar_chart') as chart):
            app.show_results(rows, app.TEXT, state['summary'])
        self.assertTrue(any('>A1–A2</div>' in call.args[0]
                            for call in markdown.call_args_list))
        counts = chart.call_args.args[0]
        self.assertEqual(counts.sum(), 5)
        self.assertEqual(list(counts.index), list(app.LEVELS))
        self.assertEqual(counts['A1'], 2)
        self.assertEqual(counts['A2'], 2)
        self.assertNotIn('A1–A2', counts)

    def test_sentence_range_and_text_row_use_the_same_single_class(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'joint.joblib'
            path.touch()
            bundle = {'config': {'variant': 'style_ordinal_0.6'},
                      'threshold_models': [object()]}

            def predictions(_bundle, sentences, with_details=False):
                self.assertTrue(with_details)
                return np.ones(len(sentences), dtype=int), [(1, 2)] * len(sentences)

            with (patch.object(app, 'MODEL_PATH', path),
                  patch.object(app, 'load_model', return_value=bundle),
                  patch.object(app, 'predict_joint', side_effect=predictions)):
                sentence_rows, hint, confirm = app.assess('I am 25 years old.', app.SENTENCE)
                text_rows, text_hint, text_confirm = app.assess(
                    'I am 25 years old. I am 25 years old.', app.TEXT)

        self.assertEqual((sentence_rows, hint, confirm),
                         ([('I am 25 years old.', 'A1–A2')], None, False))
        self.assertEqual((text_rows, text_hint, text_confirm),
                         ([('I am 25 years old.', 'A1')] * 2, None, False))
        state = {}
        app.add_history(state, 'I am 25 years old.', app.SENTENCE, sentence_rows)
        self.assertEqual(state['history'][0]['summary'], 'A1–A2')
        with (patch.object(app.st, 'markdown') as markdown,
              patch.object(app.st, 'caption') as caption):
            app.show_results(sentence_rows, app.SENTENCE, state['summary'])
        self.assertTrue(any('>A1–A2</div>' in call.args[0]
                            for call in markdown.call_args_list))
        self.assertTrue(any('исходный класс' in call.args[0]
                            for call in caption.call_args_list))

    @unittest.skipUnless(JOINT_PATH.is_file(), 'Requires local model')
    def test_real_model_keeps_original_decision_and_repeats(self):
        model = joblib.load(JOINT_PATH)
        texts = ['Yes!', 'I waited.', 'I waited.', 'I like cats.']
        original = predict_bundle(model, texts)
        ranges = predict(model, texts, with_ranges=True)
        for label, (low, high) in zip(original, ranges):
            self.assertIn(label, (low, high))
            self.assertIn(high-low, (0, 1))
        self.assertEqual(ranges[1], ranges[2])
        self.assertEqual(predict(model, texts[:1], with_ranges=True), ranges[:1])
