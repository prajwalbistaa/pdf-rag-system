import unittest
from pathlib import Path

import rag


class RagTests(unittest.TestCase):
    def test_chunk_text_respects_overlap(self) -> None:
        chunks = rag.chunk_text("abcdefghij", size=6, overlap=2)
        self.assertEqual(chunks, ["abcdef", "efghij", "ij"])

    def test_chunk_text_rejects_invalid_overlap(self) -> None:
        with self.assertRaises(ValueError):
            rag.chunk_text("text", size=4, overlap=4)

    def test_load_pdf_rejects_missing_file(self) -> None:
        with self.assertRaises(FileNotFoundError):
            rag.load_pdf("does-not-exist.pdf")

    def test_build_prompt_includes_page_and_question(self) -> None:
        prompt = rag.build_prompt(
            ["Vacation allowance is 20 days."],
            "How many vacation days?",
            [{"page": 7}],
        )
        self.assertIn("[PDF page 7]", prompt)
        self.assertIn("Vacation allowance is 20 days.", prompt)
        self.assertIn("How many vacation days?", prompt)

    def test_load_pdf_extracts_pages(self) -> None:
        pages = rag.load_pdf(Path("handbook.pdf"))
        self.assertGreater(len(pages), 0)
        self.assertIn("page", pages[0])


if __name__ == "__main__":
    unittest.main()
