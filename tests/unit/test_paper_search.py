"""Unit tests for the comparison of the search methods on human questions."""

import numpy as np
import pytest

from meridian.common.config import get_index_config, load_config
from meridian.eval import paper_search
from meridian.eval.paper_search import (
    BEST_ORDER,
    CONTROL_LIST,
    FIRST_PASSAGES,
    METRIC_LIST,
    RANDOM_ORDER,
    BootstrapConfig,
    PaperSearchConfig,
    best_order,
    build_paper_index,
    check_split,
    control_scores,
    first_papers,
    interval,
    paper_weights,
    run_paper_search,
    score_order,
)
from meridian.eval.qasper import PaperQuestion, build_split
from meridian.eval.spans import LabeledSpan
from tests.fakes import FakeReranker, words
from tests.helpers import fake_indexer_factory

pytestmark = pytest.mark.unit

TOPIC_LIST = ["encoder", "corpora", "optimizer", "annotators", "baseline", "ablation"]
RECALL_AT_5 = METRIC_LIST.index("recall_at_5")


def _payload(start: int, end: int) -> dict:
    return {"arxiv_id": "p", "version": 1, "char_start": start, "char_end": end}


def _question(*evidence: tuple[tuple[int, int], ...]) -> PaperQuestion:
    return PaperQuestion(
        "q",
        "p",
        "question",
        tuple(tuple(LabeledSpan("p", 1, start, end) for start, end in item) for item in evidence),
    )


@pytest.fixture
def config(repo_root) -> PaperSearchConfig:
    config = load_config(PaperSearchConfig, repo_root / paper_search.DEFAULT_CONFIG_PATH)
    bootstrap = config.bootstrap.model_copy(update={"resamples": 200})
    return config.model_copy(update={"bootstrap": bootstrap})


@pytest.fixture
def split():
    """Papers with one long section per topic, and one question whose words name its topic."""
    record_dict = {}
    for number in range(4):
        paragraph_dict = {
            topic: " ".join([f"{topic} detail{number}"] + [f"{topic}{n}" for n in range(60)])
            for topic in TOPIC_LIST
        }
        record_dict[f"1901.0000{number}"] = {
            "title": f"Paper {number}",
            "abstract": " ".join(f"overview{n}" for n in range(60)),
            "full_text": [
                {"section_name": topic, "paragraphs": [paragraph]}
                for topic, paragraph in paragraph_dict.items()
            ],
            "qas": [
                {
                    "question_id": f"{number}-{topic}",
                    "question": f"which {topic} is used",
                    "answers": [{"answer": {"unanswerable": False, "evidence": [paragraph]}}],
                }
                for topic, paragraph in paragraph_dict.items()
            ],
        }
    return build_split(record_dict)


# ============= Scores =============


def test_each_metric_takes_the_best_annotator():
    payload_list = [_payload(0, 10), _payload(10, 20)]
    # the first annotator marked a passage that is not ranked, the second the top one
    score_list = score_order(payload_list, _question(((50, 60),), ((0, 10),)))
    assert score_list == [1.0, 1.0, 1.0, 1.0]
    assert score_order(payload_list, _question(((50, 60),))) == [0.0, 0.0, 0.0, 0.0]


def test_best_order_covers_the_most_passages_first():
    payload_list = [_payload(0, 10), _payload(10, 40), _payload(40, 50), _payload(90, 99)]
    span_list = [LabeledSpan("p", 1, *span) for span in ((10, 20), (25, 35), (40, 50))]
    assert best_order(payload_list, span_list, k=10) == [payload_list[1], payload_list[2]]
    assert best_order(payload_list, span_list, k=1) == [payload_list[1]]


def test_the_controls_follow_the_text_and_chance():
    # the marked passage is the last of ten
    payload_list = [_payload(start, start + 10) for start in range(0, 100, 10)]
    score_dict = control_scores(
        payload_list, _question(((90, 100),)), 10, 400, np.random.default_rng(1)
    )
    assert score_dict[FIRST_PASSAGES][RECALL_AT_5] == 0.0
    assert score_dict[RANDOM_ORDER][RECALL_AT_5] == pytest.approx(0.5, abs=0.08)
    assert score_dict[BEST_ORDER] == [1.0, 1.0, 1.0, 1.0]


# ============= Intervals =============


def _bootstrap() -> BootstrapConfig:
    return BootstrapConfig(resamples=2000, confidence=0.95, seed=3)


def test_questions_of_one_paper_are_drawn_together():
    weight_matrix = paper_weights(["a", "a", "b", "c", "c", "c"], _bootstrap())
    assert (weight_matrix[:, 0] == weight_matrix[:, 1]).all()
    assert (weight_matrix[:, 3] == weight_matrix[:, 5]).all()
    assert (weight_matrix[:, 0] + weight_matrix[:, 2] + weight_matrix[:, 3] == 3).all()


def test_agreement_within_papers_widens_the_interval():
    # 20 papers with 10 questions each: all right or all wrong per paper, against a mix in each
    paper_list = [f"p{index // 10}" for index in range(200)]
    weight_matrix = paper_weights(paper_list, _bootstrap())
    same = interval(np.array([float(index // 10 % 2) for index in range(200)]), weight_matrix, 0.95)
    mixed = interval(np.array([float(index % 2) for index in range(200)]), weight_matrix, 0.95)
    assert same["value"] == mixed["value"] == 0.5
    assert same["high"] - same["low"] > 0.3
    assert mixed["high"] - mixed["low"] < 0.01


# ============= Comparison =============


def test_the_index_holds_every_paper_in_text_order(split):
    paper_index = build_paper_index(split, get_index_config(), fake_indexer_factory)
    assert set(paper_index.payload_dict) == {meta.arxiv_id for meta, _paper in split.paper_list}
    for payload_list in paper_index.payload_dict.values():
        start_list = [payload["char_start"] for payload in payload_list]
        assert start_list == sorted(start_list)
        assert len(start_list) == 7


def test_methods_are_compared_end_to_end(config, split):
    metrics = run_paper_search(
        config, "dev", split, get_index_config(), fake_indexer_factory, FakeReranker()
    )
    assert set(metrics["methods"]) == {*config.modes, *CONTROL_LIST}
    recall_dict = {name: row["recall_at_5"]["value"] for name, row in metrics["methods"].items()}
    assert recall_dict["sparse"] == recall_dict["hybrid_rerank"] == recall_dict[BEST_ORDER] == 1.0
    # seven passages per paper, so a random five hold the marked one about five times in seven
    assert recall_dict[RANDOM_ORDER] == pytest.approx(5 / 7, abs=0.08)
    # the abstract comes first, then topics one to four of six
    assert recall_dict[FIRST_PASSAGES] == pytest.approx(4 / 6)
    assert metrics["dataset"]["used"] == 24
    assert metrics["index"]["chunks"] == 28
    assert metrics["latency"]["hybrid"]["total"]["count"] == 24
    assert [item["method"] for item in metrics["comparisons"]] == [
        item.method for item in config.comparisons
    ]


def test_a_reranker_that_prefers_wrong_passages_scores_below_the_fused_order(config, split):
    class Contrary(FakeReranker):
        def score(self, query: str, text_list: list[str]) -> list[float]:
            topic = words(query)[1]
            return [float(topic not in words(text)) for text in text_list]

    metrics = run_paper_search(
        config, "dev", split, get_index_config(), fake_indexer_factory, Contrary()
    )
    difference = next(item for item in metrics["comparisons"] if item["method"] == "hybrid_rerank")
    assert difference["recall_at_5"]["high"] < 0


def test_a_search_stays_within_the_paper_of_the_question(config, split, monkeypatch):
    filter_list = []
    original = paper_search.HybridRetriever.search

    def spy(self, query, mode, k, paper_filter):
        filter_list.append(tuple(paper_filter))
        result = original(self, query, mode, k, paper_filter)
        assert {chunk.payload["arxiv_id"] for chunk in result.chunk_list} == set(paper_filter)
        return result

    monkeypatch.setattr(paper_search.HybridRetriever, "search", spy)
    run_paper_search(config, "dev", split, get_index_config(), fake_indexer_factory, FakeReranker())
    assert len(set(filter_list)) == 4


def test_unknown_mode_is_refused(config, split):
    wrong = config.model_copy(update={"modes": ["bogus"]})
    with pytest.raises(ValueError, match="bogus"):
        run_paper_search(wrong, "dev", split, get_index_config(), fake_indexer_factory)


# ============= Splits =============


def test_the_test_questions_open_once_and_on_purpose(tmp_path):
    check_split("dev", False, "paper_search", tmp_path)
    with pytest.raises(SystemExit, match="--open-test"):
        check_split("test", False, "paper_search", tmp_path)
    check_split("test", True, "paper_search", tmp_path)
    (tmp_path / "paper_search_test.json").write_text("{}")
    with pytest.raises(SystemExit, match="already used"):
        check_split("test", True, "paper_search", tmp_path)


def test_a_trial_keeps_the_questions_of_its_papers(split):
    trial = first_papers(split, 1)
    assert trial.count_dict == {"papers": 1, "used": 6}
    assert {item.arxiv_id for item in trial.question_list} == {"1901.00000"}
