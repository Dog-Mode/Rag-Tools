"""Chunk coverage and grouping must not turn one class into ten relevant hits."""
import unittest

from cadastro_rag.representation import pdm_representation
from cadastro_rag.retrieval import Retriever


class RepresentationTests(unittest.TestCase):
    def test_all_source_characters_are_preserved_and_offsets_match(self):
        text = "PDM001\nNOMES: PARAFUSO\n" + "BITOLA: M12X1,5; REFERENCIA: 00123-2RS/C3\n" * 90
        document = {"id": "PDM001", "text": text, "metadata": {"id_pdm": "PDM001"}}
        chunks = pdm_representation([document], "pdm_chunks_chars_v1")
        covered = set()
        for chunk in chunks:
            meta = chunk["metadata"]
            self.assertEqual(chunk["text"][meta["header_characters"]:], text[meta["source_start"]:meta["source_end"]])
            covered.update(range(meta["source_start"], meta["source_end"]))
        self.assertEqual(covered, set(range(len(text))))

    def test_grouping_precedes_top_k_and_rrf(self):
        docs = [{"id": "A#"+str(i), "text": "parafuso eixo", "metadata": {"id_pdm": "A"}} for i in range(12)]
        docs += [{"id": "B#0", "text": "parafuso", "metadata": {"id_pdm": "B"}}]
        retriever = Retriever(docs, lazy=True, group_by="id_pdm")
        for mode in ("textual", "semantic", "hybrid"):
            with self.subTest(mode=mode):
                hits = retriever.search("parafuso eixo", mode=mode, k=2)
                self.assertEqual({h["id"] for h in hits}, {"A", "B"})
                self.assertEqual(hits[0]["metadata"]["id_pdm"], "A")
                self.assertIn("matched_chunk", hits[0]["components"]["textual" if mode=="textual" else "semantic"])
