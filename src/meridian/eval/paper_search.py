"""The search methods compared on QASPER: keyword, vector, both fused, and both fused then reranked.

Every question is searched within its own paper through `HybridRetriever`, the code path of the
service, over an in-memory index with the configured chunker and models. A retrieved chunk is
relevant when it covers at least half of a paragraph that an annotator marked, so no model judges a
result. Three orders without a search frame the scores: the paper from its start, a random order,
and the best order any method could return.
"""

import json
import logging
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import QdrantClient

from meridian.common.config import IndexConfig, VersionedConfig, get_index_config, load_config
from meridian.common.results import (
    DIRTY_SUFFIX,
    RESULTS_DIR,
    git_sha,
    latency_summary,
    write_result,
)
from meridian.eval.metrics import coverage_by_rank, query_metrics
from meridian.eval.qasper import ArchiveConfig, PaperQuestion, QasperSplit, load_split
from meridian.eval.spans import LabeledSpan
from meridian.ingest import index as index_module
from meridian.ingest.build import PaperIndexer
from meridian.retrieval.hybrid import MODE_LIST, HybridRetriever, PassageScorer
from meridian.retrieval.rerank import get_reranker

logger = logging.getLogger(__name__)

# ============= Constants =============

DEFAULT_CONFIG_PATH = "configs/eval/paper_search.yaml"
COLLECTION = "qasper_v1"
BATCH_ID = "qasper"
SPLIT_DEV = "dev"
SPLIT_TEST = "test"
METRIC_LIST = ("recall_at_5", "recall_at_10", "mrr_at_10", "ndcg_at_10")
FIRST_PASSAGES = "first_passages"
RANDOM_ORDER = "random_order"
BEST_ORDER = "best_order"
CONTROL_LIST = (FIRST_PASSAGES, RANDOM_ORDER, BEST_ORDER)
LOG_EVERY = 100

IndexerFactory = Callable[[QdrantClient, str, int, IndexConfig], PaperIndexer]


# ============= Config =============


class DatasetConfig(BaseModel):
    """The dataset and the archive of each split."""

    model_config = ConfigDict(extra="forbid")

    name: str
    license: str
    data_dir: str
    archives: dict[str, ArchiveConfig]


class ComparisonConfig(BaseModel):
    """A difference to report: `method` minus `against`."""

    model_config = ConfigDict(extra="forbid")

    method: str
    against: str


class BootstrapConfig(BaseModel):
    """Intervals from resampled papers."""

    model_config = ConfigDict(extra="forbid")

    resamples: int = Field(gt=0)
    confidence: float = Field(gt=0.0, lt=1.0)
    seed: int


class PaperSearchConfig(VersionedConfig):
    """configs/eval/paper_search.yaml."""

    dataset: DatasetConfig
    modes: list[str]
    k: int = Field(ge=10)
    warmup_queries: int = Field(ge=0)
    random_orders: int = Field(gt=0)
    primary_metric: str
    comparisons: list[ComparisonConfig]
    bootstrap: BootstrapConfig
    output: str


# ============= Scores of one question =============


def score_order(payload_list: list[dict], question: PaperQuestion) -> list[float]:
    """
    Return the metrics of one ranking, in the order of `METRIC_LIST`.

    Annotators can mark different passages for one answer. Each metric takes the annotator for whom
    it is highest, as the dataset's own evaluator does.
    """
    metrics_list = [
        query_metrics(payload_list, list(span_list)) for span_list in question.evidence_list
    ]
    return [max(metrics[name] for metrics in metrics_list) for name in METRIC_LIST]


def best_order(payload_list: list[dict], span_list: Sequence[LabeledSpan], k: int) -> list[dict]:
    """Return up to `k` chunks, each covering the most marked passages that are still uncovered."""
    covered_list = coverage_by_rank(payload_list, list(span_list))
    order_list: list[dict] = []
    seen_set: set[int] = set()
    while len(order_list) < k:
        gain_list = [len(covered_set - seen_set) for covered_set in covered_list]
        best = int(np.argmax(gain_list))
        if gain_list[best] == 0:
            break
        order_list.append(payload_list[best])
        seen_set |= covered_list[best]
    return order_list


def control_scores(
    payload_list: list[dict],
    question: PaperQuestion,
    k: int,
    random_orders: int,
    rng: np.random.Generator,
) -> dict[str, list[float]]:
    """Return the scores of the orders that need no search; `payload_list` is in text order."""
    random_matrix = [
        score_order([payload_list[index] for index in rng.permutation(len(payload_list))], question)
        for _ in range(random_orders)
    ]
    best_matrix = [
        score_order(
            best_order(payload_list, span_list, k),
            PaperQuestion(question.qid, question.arxiv_id, question.question, (span_list,)),
        )
        for span_list in question.evidence_list
    ]
    return {
        FIRST_PASSAGES: score_order(payload_list, question),
        RANDOM_ORDER: np.mean(random_matrix, axis=0).tolist(),
        BEST_ORDER: np.max(best_matrix, axis=0).tolist(),
    }


# ============= Intervals =============


def paper_weights(paper_id_list: Sequence[str], bootstrap: BootstrapConfig) -> np.ndarray:
    """
    Draw bootstrap weights over papers.

    Returns
    -------
    weight_matrix : np.ndarray
        How often each question counts, shape (resamples, n_questions). All questions about one
        paper are always drawn together.
    """
    _, index_array = np.unique(np.asarray(paper_id_list), return_inverse=True)
    n_papers = int(index_array.max()) + 1
    draw_matrix = np.random.default_rng(bootstrap.seed).multinomial(
        n_papers, np.full(n_papers, 1.0 / n_papers), size=bootstrap.resamples
    )
    return draw_matrix[:, index_array]


def interval(value_array: np.ndarray, weight_matrix: np.ndarray, confidence: float) -> dict:
    """Return the mean over questions with its bootstrap interval."""
    sample_array = weight_matrix @ value_array / weight_matrix.sum(axis=1)
    tail = (1.0 - confidence) / 2.0 * 100.0
    low, high = np.percentile(sample_array, [tail, 100.0 - tail])
    return {"value": float(value_array.mean()), "low": float(low), "high": float(high)}


# ============= Index =============


@dataclass
class PaperIndex:
    """The searchable papers of a split and their chunks in text order."""

    client: QdrantClient
    indexer: PaperIndexer
    payload_dict: dict[str, list[dict]]


def build_paper_index(
    split: QasperSplit, index_config: IndexConfig, indexer_factory: IndexerFactory = PaperIndexer
) -> PaperIndex:
    """Chunk, embed, and index every paper of a split in memory."""
    client = QdrantClient(":memory:")
    indexer = indexer_factory(client, COLLECTION, 1, index_config)
    index_module.create_index_collection(client, COLLECTION, indexer.dense_encoder.dimension, {})
    for number, (meta, paper) in enumerate(split.paper_list, start=1):
        indexer.index_paper(meta, paper, BATCH_ID)
        if number % LOG_EVERY == 0:
            logger.info("papers indexed", extra={"papers": number})
    payload_dict: dict[str, list[dict]] = {}
    for point in index_module.iter_payloads(client, COLLECTION):
        payload = dict(point.payload or {})
        payload_dict.setdefault(payload["arxiv_id"], []).append(payload)
    for payload_list in payload_dict.values():
        payload_list.sort(key=lambda payload: payload["char_start"])
    return PaperIndex(client, indexer, payload_dict)


# ============= Comparison =============


def compare_methods(
    split: QasperSplit,
    paper_index: PaperIndex,
    reranker: PassageScorer,
    config: PaperSearchConfig,
    index_config: IndexConfig,
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """
    Score every method and control on every question.

    Returns
    -------
    score_dict, latency_dict : tuple
        Per method an array of shape (n_questions, n_metrics), and the latency per stage of the
        methods that search.
    """
    indexer = paper_index.indexer
    retriever = HybridRetriever(
        paper_index.client,
        COLLECTION,
        indexer.dense_encoder,
        indexer.sparse_encoder,
        reranker,
        index_config.retrieval,
    )
    rng = np.random.default_rng(config.bootstrap.seed)
    row_dict: dict[str, list[list[float]]] = {name: [] for name in (*config.modes, *CONTROL_LIST)}
    for question in split.question_list:
        payload_list = paper_index.payload_dict[question.arxiv_id]
        score_dict = control_scores(payload_list, question, config.k, config.random_orders, rng)
        for name, score_list in score_dict.items():
            row_dict[name].append(score_list)

    latency_dict: dict[str, dict] = {}
    for mode in config.modes:
        for question in split.question_list[: config.warmup_queries]:
            retriever.search(question.question, mode, config.k, [question.arxiv_id])
        timing_list = []
        for number, question in enumerate(split.question_list, start=1):
            result = retriever.search(question.question, mode, config.k, [question.arxiv_id])
            row_dict[mode].append(
                score_order([chunk.payload for chunk in result.chunk_list], question)
            )
            timing_list.append(result.timing_dict)
            if number % LOG_EVERY == 0:
                logger.info("questions searched", extra={"mode": mode, "questions": number})
        latency_dict[mode] = {
            stage: latency_summary([timing[stage] for timing in timing_list])
            for stage in ("rerank", "total")
        }
    return {name: np.array(row_list) for name, row_list in row_dict.items()}, latency_dict


def summarize(
    score_dict: dict[str, np.ndarray], paper_id_list: Sequence[str], config: PaperSearchConfig
) -> tuple[dict[str, dict], list[dict]]:
    """Return every method's metrics and the configured differences, with intervals."""
    weight_matrix = paper_weights(paper_id_list, config.bootstrap)
    confidence = config.bootstrap.confidence

    def summary(value_matrix: np.ndarray) -> dict:
        return {
            name: interval(value_matrix[:, column], weight_matrix, confidence)
            for column, name in enumerate(METRIC_LIST)
        }

    method_dict = {name: summary(value_matrix) for name, value_matrix in score_dict.items()}
    comparison_list = [
        {
            "method": item.method,
            "against": item.against,
            **summary(score_dict[item.method] - score_dict[item.against]),
        }
        for item in config.comparisons
    ]
    return method_dict, comparison_list


def run_paper_search(
    config: PaperSearchConfig,
    split_name: str,
    split: QasperSplit,
    index_config: IndexConfig,
    indexer_factory: IndexerFactory = PaperIndexer,
    reranker: PassageScorer | None = None,
) -> dict:
    """Index the papers of a split, compare the methods, and return the metrics block."""
    unknown_set = set(config.modes) - set(MODE_LIST)
    if unknown_set:
        raise ValueError(f"unknown search modes: {sorted(unknown_set)}")
    paper_index = build_paper_index(split, index_config, indexer_factory)
    score_dict, latency_dict = compare_methods(
        split,
        paper_index,
        reranker or get_reranker(index_config.reranker),
        config,
        index_config,
    )
    paper_id_list = [question.arxiv_id for question in split.question_list]
    method_dict, comparison_list = summarize(score_dict, paper_id_list, config)
    chunk_count_list = [len(payload_list) for payload_list in paper_index.payload_dict.values()]
    return {
        "dataset": {
            "name": config.dataset.name,
            "license": config.dataset.license,
            "split": split_name,
            "archive_sha256": config.dataset.archives[split_name].sha256,
            **split.count_dict,
            "papers_with_used_questions": len(set(paper_id_list)),
        },
        "index": {
            "chunks": sum(chunk_count_list),
            "chunks_per_paper_median": statistics.median(chunk_count_list),
            "chunker": index_config.chunker.model_dump(),
            "retrieval": index_config.retrieval.model_dump(),
            "dense": {"model": index_config.dense.model, "revision": index_config.dense.revision},
            "sparse": {"model": index_config.sparse.model},
            "reranker": {
                "model": index_config.reranker.model,
                "revision": index_config.reranker.revision,
            },
        },
        "k": config.k,
        "primary_metric": config.primary_metric,
        "methods": method_dict,
        "latency": latency_dict,
        "comparisons": comparison_list,
        "bootstrap": config.bootstrap.model_dump(),
    }


# ============= Command line =============


def check_split(split_name: str, o_open_test: bool, output: str, results_dir: Path) -> None:
    """Refuse the test questions unless they are opened on purpose, and refuse a second use."""
    if split_name != SPLIT_TEST:
        return
    if not o_open_test:
        raise SystemExit("the test questions are for the final result; pass --open-test")
    if (results_dir / f"{output}_{SPLIT_TEST}.json").exists():
        raise SystemExit("the test questions were already used; their result is in results/")


def first_papers(split: QasperSplit, count: int) -> QasperSplit:
    """Return the first `count` papers of a split with their questions, for a trial run."""
    paper_list = split.paper_list[:count]
    id_set = {meta.arxiv_id for meta, _paper in paper_list}
    question_list = [item for item in split.question_list if item.arxiv_id in id_set]
    return QasperSplit(
        paper_list, question_list, {"papers": len(paper_list), "used": len(question_list)}
    )


def table_text(metrics: dict) -> str:
    """Return the methods and differences as plain text."""
    line_list = [f"{'method':16s} " + " ".join(f"{name:>22s}" for name in METRIC_LIST)]
    for name, summary in metrics["methods"].items():
        cell_list = [
            f"{summary[key]['value']:.3f} ({summary[key]['low']:.3f}-{summary[key]['high']:.3f})"
            for key in METRIC_LIST
        ]
        line_list.append(f"{name:16s} " + " ".join(f"{cell:>22s}" for cell in cell_list))
    for item in metrics["comparisons"]:
        value = item[metrics["primary_metric"]]
        line_list.append(
            f"{item['method']} minus {item['against']}, {metrics['primary_metric']}: "
            f"{value['value']:+.3f} ({value['low']:+.3f} to {value['high']:+.3f})"
        )
    return "\n".join(line_list)


def cli_eval(args) -> int:
    """`meridian eval papers`: compare the search methods and write the results file."""
    config_path = args.config or DEFAULT_CONFIG_PATH
    config = load_config(PaperSearchConfig, config_path)
    check_split(args.split, args.o_open_test, config.output, RESULTS_DIR)
    o_trial = args.max_papers is not None
    if o_trial and args.split == SPLIT_TEST:
        raise SystemExit("a trial run uses the dev questions")
    if not o_trial and git_sha().endswith(DIRTY_SUFFIX):
        raise SystemExit("commit the code first, so that the result names the code behind it")
    split = load_split(
        config.dataset.archives[args.split], args.data_dir or config.dataset.data_dir
    )
    if o_trial:
        split = first_papers(split, args.max_papers)
    metrics = run_paper_search(config, args.split, split, get_index_config())
    print(table_text(metrics))
    if o_trial:
        print(json.dumps(metrics["latency"], indent=2))
        return 0
    output_path = write_result(
        f"{config.output}_{args.split}",
        metrics,
        config_path,
        notes=(
            "Each question is searched within its paper. A chunk is relevant when it covers at "
            "least half of a marked paragraph; with several annotators each metric takes the best "
            "one. Intervals resample papers. Latency is an in-process index on the hardware named "
            "here, one question at a time."
        ),
    )
    print(output_path)
    return 0
