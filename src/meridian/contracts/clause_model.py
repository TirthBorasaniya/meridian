"""The released clause model: a folder with a quantized language model and the description that it
was scored with.

The folder is built in the training repository. Its windows, its prompt, and its confidence rule
belong to the model, because its measured scores hold only with them. A better model replaces the
folder, and nothing here changes.
"""

import ctypes
import functools
import json
import logging
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from itertools import takewhile
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, field_validator

from meridian.common.config import file_sha256

logger = logging.getLogger(__name__)

# ============= Constants =============

DESCRIPTION_FILE = "bundle.json"
INSTRUCTION = (
    "Below is part of a contract, followed by a question about one type of clause. Answer with a "
    "JSON list of the exact passages that match, copied word for word. Answer [] if this part has "
    "no matching passage."
)
NO_CLAUSE = "[]"
FEATURE_LIST = [
    "quotes",
    "none_logit_of_none",
    "none_logit_of_quotes",
    "mean_logprob_of_quotes",
    "min_logprob_of_quotes",
]
# most likely first tokens among which the answer "none" is looked for
FIRST_TOKEN_ALTERNATIVES = 5
SMALLEST_PROBABILITY = 1e-6
# the longest token of the vocabulary has 128 bytes
LONGEST_TOKEN_BYTES = 1024

# half-open character range
Span = tuple[int, int]
Stop = Callable[[], bool]


class ReadingStoppedError(Exception):
    """Raised instead of an answer when the reading was stopped."""


class ModelUnavailableError(RuntimeError):
    """No clause model can run; the message is written for the person who runs the server."""


# ============= Description =============


class WindowSettings(BaseModel):
    """Length and overlap of the parts of a contract that the model reads, in tokens."""

    tokens: int
    overlap: int


class ConfidenceModel(BaseModel):
    """A logistic model over `FEATURE_LIST`; the first weight is the intercept."""

    features: list[str]
    center: list[float]
    scale: list[float]
    weights: list[float]

    @field_validator("features")
    @classmethod
    def _known_features(cls, value: list[str]) -> list[str]:
        if value != FEATURE_LIST:
            raise ValueError("the confidence model uses other features than this code")
        return value


class SureRule(BaseModel):
    """How sure the model has to be of a quote."""

    threshold: float
    confidence: ConfidenceModel


class ClauseRelease(BaseModel):
    """What the description says about the model file next to it."""

    model_config = ConfigDict(extra="ignore")

    name: str
    file: str
    sha256: str
    windows: WindowSettings
    context_tokens: int
    max_answer_tokens: int
    # question text per clause type
    questions: dict[str, str]
    # missing before a threshold was fitted for the model file
    abstain: SureRule | None = None

    @field_validator("file")
    @classmethod
    def _next_to_the_description(cls, value: str) -> str:
        if Path(value).name != value:
            raise ValueError("the model file has to be next to its description")
        return value


def read_release(folder: str | Path) -> ClauseRelease:
    """Return the description in a model folder."""
    text = (Path(folder).expanduser() / DESCRIPTION_FILE).read_text(encoding="utf-8")
    return ClauseRelease.model_validate_json(text)


# ============= Prompt =============


def cut_windows(text: str, offset_list: list[Span], settings: WindowSettings) -> list[Span]:
    """
    Cut a text at token boundaries into overlapping windows that cover all of it.

    Parameters
    ----------
    text : str
        The contract.
    offset_list : list of (int, int)
        Character range of every token, in order.
    settings : WindowSettings
        Length and overlap in tokens.
    """
    window_list: list[Span] = []
    first = 0
    while True:
        last = min(first + settings.tokens, len(offset_list))
        o_end = last >= len(offset_list)
        # the outer windows also take text that the tokenizer skipped at either end
        start = offset_list[first][0] if window_list else 0
        window_list.append((start, len(text) if o_end else offset_list[last - 1][1]))
        if o_end:
            return window_list
        first += settings.tokens - settings.overlap


def clause_prompt(window_text: str, clause: str, question: str) -> str:
    """Return the question about one clause type; it comes last, so a window is read only once."""
    definition = question.split("Details:", 1)[-1].strip()
    return (
        f"{INSTRUCTION}\n\n<contract>\n{window_text}\n</contract>\n\n"
        f"Clause: {clause}\nDefinition: {definition}"
    )


# ============= Answer =============


@dataclass(frozen=True)
class Reply:
    """An answer and how likely its tokens were."""

    text: str
    mean_logprob: float
    min_logprob: float
    # probability of the answer "none" when the model started to write
    none_probability: float


def parse_quotes(answer: str) -> list[str] | None:
    """Return the quotes of an answer, or None when it is no list of texts."""
    try:
        value = json.loads(answer.strip())
    except ValueError:
        return None
    if not isinstance(value, list):
        return None
    return value if all(isinstance(item, str) and item.strip() for item in value) else None


def quote_chance(reply: Reply, rule: SureRule) -> float:
    """Return the probability that an answer with a quote is right."""
    clipped = min(max(reply.none_probability, SMALLEST_PROBABILITY), 1.0 - SMALLEST_PROBABILITY)
    feature_list = [
        1.0,
        0.0,
        math.log(clipped / (1.0 - clipped)),
        reply.mean_logprob,
        reply.min_logprob,
    ]
    model = rule.confidence
    score = model.weights[0] + sum(
        weight * (value - center) / scale
        for weight, value, center, scale in zip(
            model.weights[1:], feature_list, model.center, model.scale, strict=True
        )
    )
    return 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, score))))


# ============= Model =============


class ClauseModel(Protocol):
    """What the reading of a contract needs from a model."""

    release: ClauseRelease

    def offsets(self, text: str) -> list[Span]:
        """Return the character range of every token."""

    def answer(self, prompt: str, stop: Stop) -> Reply:
        """Return the answer to one question, or raise `ReadingStoppedError`."""


class LlamaClauseModel:
    """
    The quantized model in llama.cpp on the processor, with greedy answers.

    A prompt is read from the first token that differs from the prompt before it, so the questions
    about one window share one reading of it. One reading at a time keeps it that way.
    """

    def __init__(self, folder: str | Path, threads: int) -> None:
        # the scores were measured on a processor; the variable is read when the library loads
        os.environ.setdefault("GGML_METAL_DEVICES", "0")
        import llama_cpp
        from llama_cpp.llama_chat_format import Jinja2ChatFormatter

        self.release = read_release(folder)
        path = Path(folder).expanduser() / self.release.file
        if file_sha256(path) != self.release.sha256:
            raise ValueError(f"{path.name} does not match the checksum in its description")
        self._api: Any = llama_cpp
        self._llama = llama_cpp.Llama(
            str(path),
            n_ctx=self.release.context_tokens,
            n_threads=threads,
            n_threads_batch=threads,
            # a mapped file stays in memory next to the copy that is rearranged for the processor
            use_mmap=False,
            verbose=False,
        )
        self._vocabulary = llama_cpp.llama_model_get_vocab(self._llama.model)
        self._chat = Jinja2ChatFormatter(
            template=self._llama.metadata["tokenizer.chat_template"], eos_token="", bos_token=""
        )
        self._piece = functools.lru_cache(maxsize=None)(self._read_piece)
        logger.info("clause model loaded", extra={"model": self.release.name, "threads": threads})

    def _read_piece(self, token: int) -> bytes:
        """Return the bytes of a token; the library's own function drops long ones."""
        buffer = ctypes.create_string_buffer(LONGEST_TOKEN_BYTES)
        size = self._api.llama_token_to_piece(
            self._vocabulary, token, buffer, LONGEST_TOKEN_BYTES, 0, False
        )
        if size < 0:
            raise ValueError(f"token {token} has {-size} bytes")
        return buffer.raw[:size]

    def offsets(self, text: str) -> list[Span]:
        """Return the character range of every token; tokens can share a character."""
        data = text.encode("utf-8")
        character_list, count = [], -1
        for byte in data:
            # every byte except a continuation byte starts a character
            count += (byte & 0xC0) != 0x80
            character_list.append(count)
        span_list, position = [], 0
        for token in self._llama.tokenize(data, add_bos=False, special=False):
            end = position + len(self._piece(token))
            span_list.append((character_list[position], character_list[end - 1] + 1))
            position = end
        if position != len(data):
            raise ValueError("the tokens do not spell the text")
        return span_list

    def _log_probabilities(self) -> np.ndarray:
        """Return the log probability of every token as the next one."""
        pointer = self._api.llama_get_logits_ith(self._llama.ctx, -1)
        score_array = np.ctypeslib.as_array(pointer, (self._llama.n_vocab(),)).astype(np.float64)
        score_array -= score_array.max()
        return score_array - np.log(np.exp(score_array).sum())

    def _none_probability(self, log_array: np.ndarray) -> float:
        """Return the probability of `[]` among the most likely first tokens."""
        best = np.argpartition(-log_array, FIRST_TOKEN_ALTERNATIVES)[:FIRST_TOKEN_ALTERNATIVES]
        matching = [
            float(log_array[token])
            for token in best.tolist()
            if self._piece(token).decode("utf-8", errors="replace").strip() == NO_CLAUSE
        ]
        return min(1.0, sum(math.exp(value) for value in matching))

    def _read(self, token_list: list[int], stop: Stop) -> None:
        """Read a prompt except for its last batch, and look at `stop` before every batch."""
        known_list = self._llama.input_ids[: self._llama.n_tokens].tolist()
        pairs = zip(known_list, token_list, strict=False)
        shared = sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], pairs))
        size = self._llama.n_batch
        for start in range(shared, len(token_list) - size, size):
            if stop():
                raise ReadingStoppedError
            self._llama.n_tokens = start
            self._llama.eval(token_list[start : start + size])

    def answer(self, prompt: str, stop: Stop) -> Reply:
        """Return the greedy answer to one question, or raise `ReadingStoppedError`."""
        chat = self._chat(messages=[{"role": "user", "content": prompt}]).prompt
        token_list = self._llama.tokenize(chat.encode("utf-8"), add_bos=True, special=True)
        self._read(token_list, stop)
        data, none_probability = b"", 0.0
        value_list: list[float] = []
        # a repeat penalty would punish a quote, which repeats words of the prompt
        generated = self._llama.generate(token_list, temp=0.0, repeat_penalty=1.0)
        for _, token in zip(range(self.release.max_answer_tokens), generated, strict=False):
            log_array = self._log_probabilities()
            if not value_list:
                none_probability = self._none_probability(log_array)
            value_list.append(float(log_array[token]))
            if self._api.llama_vocab_is_eog(self._vocabulary, token):
                break
            if stop():
                raise ReadingStoppedError
            data += self._piece(token)
        return Reply(
            text=data.decode("utf-8", errors="ignore"),
            mean_logprob=sum(value_list) / len(value_list),
            min_logprob=min(value_list),
            none_probability=none_probability,
        )


def load_clause_model(folder: str | Path, threads: int) -> ClauseModel:
    """
    Load the model in a folder.

    Raises
    ------
    ModelUnavailableError
        If the folder has no model, the model file is damaged, or llama.cpp is not installed.
    """
    if not (Path(folder).expanduser() / DESCRIPTION_FILE).is_file():
        raise ModelUnavailableError(
            "No clause model is set up. Set MERIDIAN_CLAUSE_MODEL to its folder and restart."
        )
    try:
        return LlamaClauseModel(folder, threads)
    except ImportError as error:
        raise ModelUnavailableError(
            "llama.cpp is not installed. Install the `contracts` extra and restart."
        ) from error
    except (OSError, ValueError) as error:
        logger.exception("clause model not loaded")
        raise ModelUnavailableError(
            "The clause model could not be loaded. The log of the server has the reason."
        ) from error
