import unittest

from app import REFUSAL_MESSAGE, is_model_refusal, split_relevant_chunks


class RefusalLogicTests(unittest.TestCase):
    def test_all_chunks_above_threshold_are_rejected(self):
        chunks = [{"distance": 0.9}, {"distance": 0.8}]
        relevant, rejected = split_relevant_chunks(chunks, max_distance=0.65)
        self.assertEqual(relevant, [])
        self.assertTrue(rejected)

    def test_relevant_chunk_is_kept(self):
        chunks = [{"distance": 0.4}, {"distance": 0.9}]
        relevant, rejected = split_relevant_chunks(chunks, max_distance=0.65)
        self.assertEqual(len(relevant), 1)
        self.assertFalse(rejected)

    def test_missing_distance_is_not_automatically_rejected(self):
        relevant, rejected = split_relevant_chunks([{"distance": None}], max_distance=0.65)
        self.assertEqual(len(relevant), 1)
        self.assertFalse(rejected)

    def test_model_refusal_is_detected(self):
        self.assertTrue(is_model_refusal(REFUSAL_MESSAGE))
        self.assertFalse(is_model_refusal("Python was created by Guido van Rossum. [1]"))


if __name__ == "__main__":
    unittest.main()
