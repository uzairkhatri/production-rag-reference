"""Route short facts to QA and operational instructions to cited source excerpts."""
from dataclasses import replace
import re

from .evidence import ABSTENTION
from .generation import Generated

_PROCEDURE = re.compile(
    r"\b(?:should|must|steps|procedures?|best practices|what controls|(?:which|what) (?:\w+ ){0,2}fields|how (?:do|can|to)|"
    r"checks are required)\b", re.I)
_ACTION = re.compile(
    r"^(?:after|before|when|during|to|do|never|avoid|add|apply|attach|authenticate|"
    r"back up|capture|check|choose|compare|configure|confirm|connect|copy|count|create|"
    r"delete|disable|enable|ensure|evaluate|export|filter|include|install|keep|log|make|"
    r"measure|monitor|open|preserve|prevent|publish|queue|recheck|record|redact|remove|"
    r"replace|require|reserve|restart|restore|retry|return|review|roll|rotate|run|save|"
    r"select|set|start|stop|store|test|track|trim|update|use|validate|verify)\b|"
    r"\b(?:must|should)\b", re.I)
_STOP = set("a an and are as at be before by can could did do does for from how i in into is "
            "it must of on or our should steps that the this to we what when where which with "
            "would you your after during first last next".split())


def terms(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {re.sub(r"(?:ies|ied)$", "y", w) if w.endswith(("ies", "ied")) else
            re.sub(r"(?:ing|ed|es|s)$", "", w) if len(w) > 4 else w
            for w in words if w not in _STOP}


def parts(question):
    clauses = re.split(r"\s+(?:and|then)\s+(?=(?:how|what|which|where|when|who|why)\b)",
                       question.strip(), flags=re.I)
    if len(clauses) == 1 and _PROCEDURE.search(question):
        # Coordinated passive verbs, e.g. "be rotated and stored".
        pair = re.search(r"\bbe\s+(\w+ed)\s+and\s+(\w+ed\b.*)", question, re.I)
        if pair:
            return [question[:pair.end(1)], "How should we " + pair[2]]
    return clauses


def instructions(question, hits):
    subject = terms(question)
    focus = terms(re.split(r"[.!?]\s+", question)[-1])
    best = None
    for hit in hits:
        sentences = re.split(r"(?<=[.!?])\s+", hit.chunk.text)
        for i, sentence in enumerate(sentences):
            if not _ACTION.search(sentence):
                continue
            passage = " ".join(sentences[i:i + 2])
            matches = subject & terms(passage)
            if not focus & matches or len(matches) < 2 or len(matches) * 3 < len(subject):
                continue
            rank = (len(matches), len(subject & terms(sentence)), hit.score)
            if best is None or rank > best[0]:
                # Keep the antecedent of instructions such as "Return that metadata".
                if i and re.search(r"^\w+ (?:that|these|those|this|it|them)\b", sentence, re.I):
                    passage = sentences[i - 1] + " " + sentence
                best = rank, hit, passage
    if best is None:
        return Generated(ABSTENTION, (), "missing_procedure")
    _, hit, passage = best
    excerpt = replace(hit, chunk=replace(hit.chunk, text=passage))
    return Generated(passage, (excerpt,), "procedure_excerpt")


class HybridGenerator:
    def __init__(self, qa):
        self.qa = qa

    def generate(self, question, hits, max_words):
        if len(question.encode("utf-8")) > 2048:
            return Generated(ABSTENTION, (), "question_too_long")
        clauses = parts(question)
        if len(clauses) > 3:
            return Generated(ABSTENTION, (), "too_many_clauses")
        visible = []
        for hit in hits:
            if hit.score <= 0 or max_words <= 0:
                continue
            words = hit.chunk.text.split()
            if not words:
                continue
            text = " ".join(words[:max_words])
            if len(words) > max_words:
                # A truncated final instruction can omit a critical condition.
                ends = [m.end() for m in re.finditer(r"[.!?](?=\s|$)", text)]
                text = text[:ends[-1]] if ends else ""
            max_words -= min(len(words), max_words)
            if text:
                visible.append(replace(hit, chunk=replace(hit.chunk, text=text)))
        if not visible:
            return Generated(ABSTENTION, (), "no_positive_context")
        budget = sum(len(h.chunk.text.split()) for h in visible)
        answers, sources = [], {}
        for clause in clauses:
            if _PROCEDURE.search(clause):
                result = instructions(clause, visible)
            else:
                result = self.qa.generate(clause, visible, budget)
            if not result.used:
                reason = "incomplete_compound" if len(clauses) > 1 else result.evidence_reason
                return Generated(ABSTENTION, (), reason)
            if len(clauses) == 1:
                return result
            refs = []
            for hit in result.used:
                previous = sources.get(hit.chunk.id)
                if previous is None:
                    sources[hit.chunk.id] = hit
                elif hit.evidence not in previous.evidence:
                    sources[hit.chunk.id] = replace(
                        previous, evidence_text=previous.evidence + " … " + hit.evidence)
                refs.append(f"[{list(sources).index(hit.chunk.id) + 1}]")
            answers.append(" ".join(refs) + " " + result.text)
        return Generated("\n".join(answers), tuple(sources.values()), "compound_evidence")
