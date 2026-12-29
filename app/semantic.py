"""Opt-in local RoBERTa QA. The default generator has no model dependencies."""
from dataclasses import replace
from pathlib import Path
import math

from .evidence import ABSTENTION
from .generation import Generated


def best_span(context, encoding, starts, ends):
    """Compare valid context spans with the null answer at the first token."""
    offsets = encoding.offsets
    ids = encoding.sequence_ids
    null_score = float(starts[0]) + float(ends[0])
    best = (0.0, "")
    for i, part in enumerate(ids):
        if part != 1:
            continue
        for j in range(i, min(i + 30, len(ids))):
            if ids[j] != 1:
                break
            margin = float(starts[i]) + float(ends[j]) - null_score
            if margin > best[0]:
                answer = context[offsets[i][0]:offsets[j][1]].strip()
                if answer:
                    best = margin, answer
    return best


class SemanticGenerator:
    min_margin = 0.0

    def __init__(self, directory, min_margin=0.0):
        if not math.isfinite(min_margin) or min_margin < 0:
            raise ValueError("RAG_MIN_QA_MARGIN must be finite and nonnegative")
        self.min_margin = min_margin
        import onnxruntime as ort
        ort.disable_telemetry_events()
        from tokenizers import Tokenizer

        root = Path(directory)
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=384, strategy="only_second", stride=64)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(root / "model_quantized.onnx"), options,
                                            providers=["CPUExecutionProvider"])

    def score(self, question, context):
        import numpy as np

        encoded = self.tokenizer.encode(question, context)
        best = (0.0, "")
        for window in [encoded, *encoded.overflowing]:
            starts, ends = self.session.run(["start_logits", "end_logits"], {
                "input_ids": np.asarray([window.ids], dtype=np.int64),
                "attention_mask": np.asarray([window.attention_mask], dtype=np.int64),
            })
            result = best_span(context, window, starts[0], ends[0])
            if result[0] > best[0]:
                best = result
        return best

    def generate(self, question, hits, max_words):
        if len(question.encode("utf-8")) > 2048 or len(self.tokenizer.encode(question).ids) > 128:
            return Generated(ABSTENTION, (), "question_too_long")
        best_margin = 0.0
        result = Generated(ABSTENTION, (), "no_positive_context")
        remaining = max_words
        for hit in hits:
            if hit.score <= 0 or remaining <= 0:
                continue
            words = hit.chunk.text.split()[:remaining]
            if not words:
                continue
            remaining -= len(words)
            context = " ".join(words)
            if len(context.encode("utf-8")) > 32768:
                return Generated(ABSTENTION, (), "context_too_long")
            margin, answer = self.score(question, context)
            if margin > best_margin and answer and answer in context:
                best_margin = margin
                result = Generated(answer, (replace(hit, evidence_text=answer),), "semantic_span")
            elif not result.used:
                result = Generated(ABSTENTION, (), "semantic_null")
        if result.used and best_margin <= self.min_margin:
            return Generated(ABSTENTION, (), "low_qa_margin")
        return result
