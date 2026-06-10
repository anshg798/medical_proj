"""
Clinical NLP Service (port 8004)
================================

Implements clinical-NLP concepts from the DeepLearning.AI
*AI for Medicine* specialization:

* BERT tokenisation for clinical text (with a deterministic offline
  fallback so the core logic is testable without downloading model weights)
* NegBio-style rule-based negation detection
* BioC-format structured output

The numerical/text core is exposed as importable functions so it can be
unit-tested independently of the FastAPI server and without network access.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from fastapi import FastAPI
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")


def basic_tokenize(text: str) -> List[str]:
    """Deterministic, offline word/punctuation tokenizer.

    Lower-cases the input and splits into alphanumeric runs and individual
    punctuation marks. Used as the default and as a fallback when the
    HuggingFace ``transformers`` BERT tokenizer is unavailable.
    """
    return _WORD_RE.findall(text.lower())


def bert_tokenize(text: str, model_name: str = "bert-base-uncased") -> List[str]:
    """Tokenise clinical text with a BERT WordPiece tokenizer.

    Falls back to :func:`basic_tokenize` (with ``[CLS]``/``[SEP]`` markers)
    when ``transformers`` or the model weights are unavailable, so behaviour
    is deterministic in offline / test environments.
    """
    try:  # pragma: no cover - exercised only when transformers is installed
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_name)
        return tok.tokenize(text)
    except Exception:
        return ["[CLS]"] + basic_tokenize(text) + ["[SEP]"]


# ---------------------------------------------------------------------------
# NegBio-style negation detection
# ---------------------------------------------------------------------------

# Trigger phrases that negate a following clinical concept.
NEGATION_TRIGGERS: Tuple[str, ...] = (
    "no",
    "not",
    "without",
    "denies",
    "denied",
    "negative for",
    "absence of",
    "free of",
    "no evidence of",
    "no sign of",
    "ruled out",
    "rules out",
    "unremarkable for",
)

# Tokens that terminate the scope of a negation (pseudo-conjunctions).
SCOPE_TERMINATORS: Tuple[str, ...] = (
    "but",
    "however",
    "though",
    "although",
    "yet",
    "except",
    ".",
    ";",
    ",",
)


def detect_negation(text: str, concept: str) -> bool:
    """Return ``True`` if ``concept`` appears negated in ``text``.

    A NegBio/NegEx-style heuristic: a concept is negated when a negation
    trigger precedes it within the same clause (i.e. no scope terminator
    occurs between the trigger and the concept).
    """
    lower = text.lower()
    concept = concept.lower().strip()
    concept_pos = lower.find(concept)
    if concept_pos == -1:
        return False

    # window of text before the concept, within the current clause
    prefix = lower[:concept_pos]
    # cut the prefix at the last scope terminator so triggers in a previous
    # clause don't leak across.
    last_term = -1
    for term in SCOPE_TERMINATORS:
        idx = prefix.rfind(term)
        if idx > last_term:
            last_term = idx
    clause = prefix[last_term + 1 :]

    for trigger in NEGATION_TRIGGERS:
        # match the trigger as a whole word / phrase
        if re.search(r"(?:^|\b)" + re.escape(trigger) + r"\b", clause):
            return True
    return False


def extract_concepts(text: str, vocabulary: Sequence[str]) -> List[Dict[str, object]]:
    """Find vocabulary concepts in text with character offsets and negation.

    Returns a list of ``{"concept", "start", "end", "negated"}`` dicts, one
    per (non-overlapping) occurrence, ordered by position.
    """
    lower = text.lower()
    found: List[Dict[str, object]] = []
    for concept in vocabulary:
        c = concept.lower()
        start = 0
        while True:
            idx = lower.find(c, start)
            if idx == -1:
                break
            found.append(
                {
                    "concept": concept,
                    "start": idx,
                    "end": idx + len(concept),
                    "negated": detect_negation(text, concept),
                }
            )
            start = idx + len(c)
    found.sort(key=lambda d: d["start"])
    return found


# ---------------------------------------------------------------------------
# BioC output
# ---------------------------------------------------------------------------


def to_bioc(text: str, concepts: List[Dict[str, object]], doc_id: str = "1") -> Dict:
    """Serialise extracted concepts into a BioC-style JSON structure."""
    annotations = []
    for i, c in enumerate(concepts):
        annotations.append(
            {
                "id": str(i),
                "text": text[int(c["start"]) : int(c["end"])],
                "infons": {
                    "type": "clinical_concept",
                    "negation": "true" if c["negated"] else "false",
                },
                "locations": [
                    {"offset": int(c["start"]), "length": int(c["end"]) - int(c["start"])}
                ],
            }
        )
    return {
        "source": "clinical-nlp-service",
        "documents": [
            {
                "id": doc_id,
                "passages": [
                    {"offset": 0, "text": text, "annotations": annotations}
                ],
            }
        ],
    }


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(title="Clinical NLP Service", version="1.0.0")


class ExtractRequest(BaseModel):
    text: str
    vocabulary: List[str] = Field(default_factory=list)
    doc_id: str = "1"


class TokenizeRequest(BaseModel):
    text: str
    use_bert: bool = False


class NegateRequest(BaseModel):
    text: str
    concept: str


class NegateResponse(BaseModel):
    concept: str
    negated: bool


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "nlp"}


@app.post("/extract")
def extract_endpoint(req: ExtractRequest) -> Dict:
    concepts = extract_concepts(req.text, req.vocabulary)
    return to_bioc(req.text, concepts, doc_id=req.doc_id)


@app.post("/tokenize")
def tokenize_endpoint(req: TokenizeRequest) -> Dict:
    tokens = bert_tokenize(req.text) if req.use_bert else basic_tokenize(req.text)
    return {"tokens": tokens, "n_tokens": len(tokens)}


@app.post("/negate", response_model=NegateResponse)
def negate_endpoint(req: NegateRequest) -> NegateResponse:
    return NegateResponse(
        concept=req.concept, negated=detect_negation(req.text, req.concept)
    )


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8004)
