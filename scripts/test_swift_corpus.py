import random
import unittest

from swift_corpus import Document, SHARES, pack


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("Unexpected implicit special tokens")
        return type("Encoding", (), {"ids": list(text.encode())})()

    def token_to_id(self, token):
        if token != "<|im_end|>":
            raise AssertionError(f"Unexpected special token {token}")
        return 0


class CorpusTests(unittest.TestCase):
    def test_packs_disjoint_sequences_of_exact_width(self):
        documents = [Document(str(i), str(i) * 2) for i in range(80)]
        first = list(pack(documents, Tokenizer(), random.Random(21), width=7))
        second = list(pack(documents, Tokenizer(), random.Random(21), width=7))
        self.assertEqual(first, second)
        self.assertEqual([split for split, count in SHARES.items() for _ in range(count)],
                         [split for split, _, _ in first])
        sources = []
        for _, tokens, row in first:
            self.assertEqual(len(tokens), 7)
            sources.extend(d["source"] for d in row)
        self.assertEqual(len(sources), len(set(sources)))

    def test_duplicate_text_does_not_count_as_another_document(self):
        documents = [Document(str(i), "same text") for i in range(30)]
        with self.assertRaisesRegex(ValueError, "Too few distinct source documents"):
            list(pack(documents, Tokenizer(), random.Random(21), width=7))


if __name__ == "__main__":
    unittest.main()
