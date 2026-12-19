from __future__ import annotations

import unittest

from norma.retrieval import fuse_channels


class FusionTests(unittest.TestCase):
    def test_rrf_uses_rank_not_incompatible_raw_score_scale(self) -> None:
        fused = fuse_channels(
            {
                "visual": ["1", "2"],
                "context": ["2", "1"],
            },
            weights={"visual": 1.0, "context": 1.0},
        )

        self.assertEqual(fused[0].doc_id, "1")
        self.assertEqual(set(fused[0].channel_ranks.keys()), {"visual", "context"})
        self.assertEqual(set(fused[1].channel_ranks.keys()), {"visual", "context"})

    def test_weight_can_prioritize_ocr_ranking_without_using_its_cosine_value(self) -> None:
        fused = fuse_channels(
            {
                "visual": ["1"],
                "ocr_dense": ["2"],
            },
            weights={"visual": 0.4, "ocr_dense": 1.5},
        )

        self.assertEqual(fused[0].doc_id, "2")


if __name__ == "__main__":
    unittest.main()


def test_fusion_deduplicates_each_source_and_breaks_ties_by_id():
    fused = fuse_channels(
        {
            "visual": ["2", "2"],
            "text": ["1"],
        }
    )
    assert [int(hit.doc_id) for hit in fused] == [1, 2]
    assert fused[0].score == fused[1].score
