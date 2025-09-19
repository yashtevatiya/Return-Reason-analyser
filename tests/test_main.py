import unittest
from unittest.mock import patch
import pandas as pd
from src import main

class TestReturnReasonAnalyzer(unittest.TestCase):
    def test_simulate_data(self):
        df = main.simulate_data()
        self.assertEqual(len(df), 10)
        self.assertIn('order_id', df.columns)
        self.assertIn('return_reason_text', df.columns)

    @patch('src.main.pipeline')
    def test_analyze_sentiment(self, mock_pipeline):
        mock_pipeline.return_value = lambda x: [{'label': 'NEGATIVE', 'score': 0.99}]
        df = main.simulate_data()
        df = main.analyze_sentiment(df)
        self.assertTrue('sentiment' in df.columns)
        self.assertTrue(all(df['sentiment'] == 'NEGATIVE'))

    @patch('src.main.pipeline')
    def test_classify_reasons(self, mock_pipeline):
        mock_pipeline.return_value = lambda x, y: {'labels': ['Damaged Product']}
        df = main.simulate_data()
        df = main.classify_reasons(df)
        self.assertTrue('classified_reason' in df.columns)
        self.assertTrue(all(df['classified_reason'] == 'Damaged Product'))

if __name__ == "__main__":
    unittest.main()
