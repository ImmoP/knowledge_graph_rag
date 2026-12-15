"""The local GLiNER server's post-filter, the same contract kg.py validates against."""
import gliner_server


def test_post_filter_keeps_only_in_bounds_entities_at_or_above_the_floor():
    text = "We train BERT on GLUE and report F1."
    entities = {
        "method": [
            {"text": "BERT", "confidence": 0.94, "start": 9, "end": 13},
            {"text": "GLUE", "confidence": 0.74, "start": 17, "end": 21},   # below 0.75
            {"text": "F1", "confidence": 0.99, "start": 33, "end": 34},     # wrong offset
            {"text": "BERT", "confidence": 0.94, "start": 9, "end": 99},    # out of bounds
            {"text": "BERT", "confidence": float("nan"), "start": 9, "end": 13},
            {"text": "BERT", "confidence": True, "start": 9, "end": 13},
        ],
        "dataset": [], "task": [], "metric": [],
    }
    kept = gliner_server.filter_entities(text, entities)
    assert set(kept) == {"method", "dataset", "task", "metric"}   # label set is never narrowed
    assert kept["method"] == [{"text": "BERT", "confidence": 0.94, "start": 9, "end": 13}]
