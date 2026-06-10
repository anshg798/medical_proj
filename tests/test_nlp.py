"""Tests for the Clinical NLP Service core logic (12 tests)."""

import nlp_main as nm


# --------------------------------------------------------------------------
# Tokenisation
# --------------------------------------------------------------------------


def test_basic_tokenize_lowercases():
    assert nm.basic_tokenize("No Acute Disease") == ["no", "acute", "disease"]


def test_basic_tokenize_splits_punctuation():
    assert nm.basic_tokenize("pneumonia, effusion.") == [
        "pneumonia",
        ",",
        "effusion",
        ".",
    ]


def test_basic_tokenize_empty():
    assert nm.basic_tokenize("") == []


def test_bert_tokenize_fallback_wraps_markers():
    # transformers is not installed in the test env -> deterministic fallback
    tokens = nm.bert_tokenize("no edema")
    assert tokens[0] == "[CLS]" and tokens[-1] == "[SEP]"
    assert "no" in tokens and "edema" in tokens


# --------------------------------------------------------------------------
# Negation detection
# --------------------------------------------------------------------------


def test_negation_simple_no():
    assert nm.detect_negation("No evidence of pneumonia.", "pneumonia") is True


def test_negation_denies():
    assert nm.detect_negation("Patient denies chest pain.", "chest pain") is True


def test_negation_without():
    assert nm.detect_negation("Lungs clear without effusion.", "effusion") is True


def test_negation_absent_concept_returns_false():
    assert nm.detect_negation("No evidence of pneumonia.", "fracture") is False


def test_negation_positive_assertion_false():
    assert nm.detect_negation("There is pneumonia in the right lung.", "pneumonia") is False


def test_negation_scope_terminator_blocks():
    # negation applies before 'but'; cardiomegaly is after the terminator
    text = "No pneumonia, but cardiomegaly is present."
    assert nm.detect_negation(text, "cardiomegaly") is False
    assert nm.detect_negation(text, "pneumonia") is True


# --------------------------------------------------------------------------
# Concept extraction + BioC
# --------------------------------------------------------------------------


def test_extract_concepts_offsets_and_negation():
    text = "No pneumonia. Mild cardiomegaly present."
    concepts = nm.extract_concepts(text, ["pneumonia", "cardiomegaly"])
    by_name = {c["concept"]: c for c in concepts}
    assert by_name["pneumonia"]["negated"] is True
    assert by_name["cardiomegaly"]["negated"] is False
    # offsets point at the right substrings
    p = by_name["pneumonia"]
    assert text[p["start"]:p["end"]].lower() == "pneumonia"


def test_to_bioc_structure():
    text = "No pneumonia."
    concepts = nm.extract_concepts(text, ["pneumonia"])
    bioc = nm.to_bioc(text, concepts, doc_id="42")
    assert bioc["documents"][0]["id"] == "42"
    ann = bioc["documents"][0]["passages"][0]["annotations"]
    assert len(ann) == 1
    assert ann[0]["infons"]["negation"] == "true"
    assert ann[0]["locations"][0]["length"] == len("pneumonia")
