import asyncio
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import spacy
import torch
from spacy.tokens import Doc


class EvaluationService:
    """Hybrid NLP pipeline for scoring technical interview answers across 7 metrics."""

    def __init__(self) -> None:
        """Initialize transformer models, spaCy parser, and scoring lexicons."""
        self._embedding_model = None
        self._tokenizer = None
        self._bert_model = None
        self._semantic_backend_error: Optional[str] = None
        self._initialize_semantic_models()

        self._nlp = self._load_spacy_pipeline()
        self._word_pattern = re.compile(r"[a-zA-Z][a-zA-Z0-9_+#.-]{1,}")
        self._complexity_pattern = re.compile(r"\bO\s*\(\s*[^\)]+\)")
        self._stop_words = {
            "the",
            "and",
            "that",
            "with",
            "from",
            "have",
            "this",
            "into",
            "about",
            "there",
            "their",
            "what",
            "when",
            "where",
            "while",
            "will",
            "would",
            "could",
            "should",
            "which",
            "your",
            "than",
            "them",
            "they",
            "such",
            "also",
            "very",
            "each",
            "been",
            "being",
            "does",
            "doing",
            "done",
            "only",
            "just",
            "over",
            "under",
            "more",
            "most",
            "some",
            "many",
        }
        self._reasoning_cues = {
            "because",
            "therefore",
            "thus",
            "hence",
            "due to",
            "as a result",
            "consequently",
            "which means",
            "so that",
            "if",
            "then",
            "for example",
            "for instance",
            "in order to",
            "trade-off",
            "however",
            "whereas",
            "although",
        }
        self._layering_cues = {
            "first",
            "second",
            "third",
            "initially",
            "next",
            "finally",
            "at a high level",
            "internally",
            "under the hood",
            "edge case",
            "trade-off",
            "in practice",
        }
        self._technical_keywords = {
            "algorithm",
            "latency",
            "throughput",
            "consistency",
            "availability",
            "partition",
            "deadlock",
            "concurrency",
            "index",
            "normalization",
            "denormalization",
            "join",
            "optimizer",
            "hash",
            "b-tree",
            "cache",
            "locking",
            "thread",
            "mutex",
            "semaphore",
            "transaction",
            "isolation",
            "replication",
            "sharding",
            "complexity",
            "memory",
            "cpu",
            "kernel",
            "scheduler",
            "timeout",
            "retry",
            "idempotent",
            "quorum",
            "raft",
            "paxos",
            "ac",
            "cap",
            "acid",
            "mvcc",
            "index scan",
            "full table scan",
        }
        self._contradiction_pairs = {
            ("increase", "decrease"),
            ("higher", "lower"),
            ("synchronous", "asynchronous"),
            ("blocking", "non-blocking"),
            ("strong consistency", "eventual consistency"),
            ("normalized", "denormalized"),
            ("centralized", "distributed"),
        }

    def _initialize_semantic_models(self) -> None:
        """Load sentence-transformers and BERT models with graceful fallback."""
        try:
            from sentence_transformers import SentenceTransformer
            from transformers import AutoModel, AutoTokenizer

            self._embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
            self._tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
            self._bert_model = AutoModel.from_pretrained("bert-base-uncased")
            self._bert_model.eval()
        except Exception as exc:
            self._semantic_backend_error = str(exc)
            self._embedding_model = None
            self._tokenizer = None
            self._bert_model = None

    async def evaluate_answer(
        self,
        topic: str,
        question: str,
        reference_answer: str,
        answer: str,
    ) -> Dict[str, object]:
        """Async wrapper for FastAPI routes; executes heavy NLP pipeline off the event loop."""
        return await asyncio.to_thread(
            self._evaluate_sync,
            question,
            answer,
            reference_answer,
            topic,
        )

    def _evaluate_sync(
        self,
        question: str,
        answer: str,
        reference_answer: Optional[str] = None,
        topic: Optional[str] = None,
    ) -> Dict[str, object]:
        """Compute metric scores, explainability text, and compatibility fields for API responses."""
        clean_question = question.strip()
        clean_answer = answer.strip()
        clean_reference = (reference_answer or "").strip()
        clean_topic = (topic or "").strip()

        question_doc = self._nlp(clean_question)
        answer_doc = self._nlp(clean_answer)
        reference_doc = self._nlp(clean_reference) if clean_reference else None

        answer_words = self._extract_words(clean_answer)
        answer_terms = self._extract_terms(clean_answer)
        question_terms = self._extract_terms(clean_question)
        topic_terms = self._extract_terms(clean_topic)
        reference_terms = self._extract_terms(clean_reference) if clean_reference else set()

        question_answer_sim = self._semantic_similarity(clean_question, clean_answer)
        question_topic_sim = self._semantic_similarity(clean_topic, clean_answer) if clean_topic else question_answer_sim

        relevance_score, relevance_why = self._score_relevance(
            question_answer_sim,
            question_topic_sim,
            answer_words,
        )

        depth_score, depth_why = self._score_depth(answer_doc, answer_words, answer_terms)
        specificity_score, specificity_why = self._score_specificity(
            clean_question,
            clean_reference,
            clean_answer,
            answer_words,
            answer_terms,
            question_terms.union(topic_terms),
            reference_terms,
        )
        reasoning_score, reasoning_why = self._score_reasoning(answer_doc, clean_answer)
        structure_score, structure_why = self._score_structure(answer_doc, clean_answer)
        completeness_score, completeness_why = self._score_completeness(
            question_doc,
            answer_doc,
            clean_answer,
        )
        accuracy_score, accuracy_why = self._score_accuracy(
            clean_answer,
            clean_question,
            clean_reference,
            answer_doc,
            reference_doc,
        )

        metric_scores = {
            "depth": self._round_score(depth_score),
            "structure": self._round_score(structure_score),
            "relevance": self._round_score(relevance_score),
            "accuracy": self._round_score(accuracy_score),
            "specificity": self._round_score(specificity_score),
            "reasoning": self._round_score(reasoning_score),
            "completeness": self._round_score(completeness_score),
        }

        overall_score = self._round_score(float(np.mean(list(metric_scores.values()))))

        explanations = {
            "depth": depth_why,
            "structure": structure_why,
            "relevance": relevance_why,
            "accuracy": accuracy_why,
            "specificity": specificity_why,
            "reasoning": reasoning_why,
            "completeness": completeness_why,
        }
        weaknesses = self._build_weaknesses(metric_scores, explanations)

        compatibility_metrics = {
            "Depth": metric_scores["depth"],
            "Structure": metric_scores["structure"],
            "Relevance": metric_scores["relevance"],
            "Accuracy": metric_scores["accuracy"],
            "Technical Specificity": metric_scores["specificity"],
            "Reasoning / Justification": metric_scores["reasoning"],
            "Completeness": metric_scores["completeness"],
        }
        compatibility_feedback = {
            "Depth": explanations["depth"],
            "Structure": explanations["structure"],
            "Relevance": explanations["relevance"],
            "Accuracy": explanations["accuracy"],
            "Technical Specificity": explanations["specificity"],
            "Reasoning / Justification": explanations["reasoning"],
            "Completeness": explanations["completeness"],
        }

        strongest = max(metric_scores, key=metric_scores.get)
        weakest = min(metric_scores, key=metric_scores.get)
        summary = (
            f"Strongest area: {strongest} ({metric_scores[strongest]:.2f}). "
            f"Most improvement needed: {weakest} ({metric_scores[weakest]:.2f})."
        )

        return {
            "depth": metric_scores["depth"],
            "structure": metric_scores["structure"],
            "relevance": metric_scores["relevance"],
            "accuracy": metric_scores["accuracy"],
            "specificity": metric_scores["specificity"],
            "reasoning": metric_scores["reasoning"],
            "completeness": metric_scores["completeness"],
            "overall": overall_score,
            "weaknesses": weaknesses,
            "explanations": explanations,
            "overall_score": overall_score,
            "metrics": compatibility_metrics,
            "feedback": compatibility_feedback,
            "summary": summary,
        }

    def _score_relevance(self, qa_similarity: float, topic_similarity: float, answer_words: Sequence[str]) -> Tuple[float, str]:
        """Score topical alignment using semantic embeddings and answer sufficiency penalty."""
        length_penalty = min(1.0, len(answer_words) / 28.0)
        blended = self._clip01(0.75 * qa_similarity + 0.25 * topic_similarity)
        score = 100.0 * blended * length_penalty
        why = (
            f"Embedding similarity(question, answer)={qa_similarity:.2f}, "
            f"topic support={topic_similarity:.2f}, length factor={length_penalty:.2f}."
        )
        return score, why

    def _score_depth(self, answer_doc: Doc, answer_words: Sequence[str], answer_terms: Set[str]) -> Tuple[float, str]:
        """Estimate conceptual depth from layered explanation cues, length, and concept density."""
        sentence_count = max(1, len(list(answer_doc.sents)))
        word_count = len(answer_words)
        concept_density = len(answer_terms) / max(word_count, 1)

        lowered = answer_doc.text.lower()
        layering_hits = sum(lowered.count(cue) for cue in self._layering_cues)
        elaboration_hits = len(re.findall(r"\b(why|how|trade-?off|edge case|failure|bottleneck|constraint)\b", lowered))

        sentence_factor = min(1.0, sentence_count / 7.0)
        length_factor = min(1.0, word_count / 180.0)
        concept_factor = self._clip01(concept_density / 0.35)
        layering_factor = min(1.0, (layering_hits + elaboration_hits) / 8.0)

        score = 100.0 * (
            0.30 * sentence_factor
            + 0.30 * length_factor
            + 0.20 * concept_factor
            + 0.20 * layering_factor
        )
        why = (
            f"Sentences={sentence_count}, words={word_count}, concept density={concept_density:.2f}, "
            f"layered-explanation cues={layering_hits + elaboration_hits}."
        )
        return score, why

    def _score_specificity(
        self,
        question: str,
        reference_answer: str,
        answer: str,
        answer_words: Sequence[str],
        answer_terms: Set[str],
        expected_terms: Set[str],
        reference_terms: Set[str],
    ) -> Tuple[float, str]:
        """Score technical specificity from keyword coverage, complexity mentions, and concrete terms."""
        lowered_answer = answer.lower()
        technical_hits = sum(1 for kw in self._technical_keywords if kw in lowered_answer)
        complexity_hits = len(self._complexity_pattern.findall(answer))
        acronym_hits = len(re.findall(r"\b[A-Z]{2,}\b", answer))

        combined_expected = set(expected_terms)
        combined_expected.update(reference_terms)
        overlap = len(answer_terms.intersection(combined_expected)) / max(len(combined_expected), 1)

        avg_word_len = float(np.mean([len(word) for word in answer_words])) if answer_words else 0.0
        lexical_precision = self._clip01((avg_word_len - 4.0) / 5.0)

        technical_factor = min(1.0, technical_hits / 10.0)
        complexity_factor = min(1.0, complexity_hits / 2.0)
        acronym_factor = min(1.0, acronym_hits / 4.0)

        score = 100.0 * (
            0.40 * overlap
            + 0.25 * technical_factor
            + 0.15 * complexity_factor
            + 0.10 * acronym_factor
            + 0.10 * lexical_precision
        )

        why = (
            f"Technical keywords={technical_hits}, complexity mentions={complexity_hits}, acronyms={acronym_hits}, "
            f"expected-concept overlap={overlap:.2f}."
        )
        return score, why

    def _score_reasoning(self, answer_doc: Doc, answer: str) -> Tuple[float, str]:
        """Measure causality and logical flow using discourse cues and dependency links."""
        lowered = answer.lower()
        cue_hits = sum(lowered.count(cue) for cue in self._reasoning_cues)

        connective_tokens = 0
        causal_dependencies = 0
        for token in answer_doc:
            if token.dep_ in {"mark", "advcl", "cc", "conj"}:
                connective_tokens += 1
            if token.lemma_.lower() in {"cause", "result", "imply", "lead", "justify"}:
                causal_dependencies += 1

        sentence_count = max(1, len(list(answer_doc.sents)))
        flow_factor = self._clip01((connective_tokens + causal_dependencies) / (sentence_count * 3.0))
        cue_factor = min(1.0, cue_hits / 7.0)

        score = 100.0 * (0.60 * cue_factor + 0.40 * flow_factor)
        why = (
            f"Reasoning cues={cue_hits}, logical connectors={connective_tokens}, "
            f"causal lemmas={causal_dependencies}."
        )
        return score, why

    def _score_structure(self, answer_doc: Doc, answer: str) -> Tuple[float, str]:
        """Evaluate organization quality with sentence boundaries, parse validity, and formatting signals."""
        sentences = [sent for sent in answer_doc.sents if sent.text.strip()]
        sentence_count = len(sentences)
        words = [token for token in answer_doc if token.is_alpha]
        avg_sentence_length = len(words) / max(sentence_count, 1)

        parse_valid_sentences = 0
        for sent in sentences:
            if any(token.dep_ == "ROOT" for token in sent):
                parse_valid_sentences += 1

        parse_factor = parse_valid_sentences / max(sentence_count, 1)
        sentence_factor = 1.0 - abs(min(sentence_count, 10) - 5) / 5.0
        sentence_factor = self._clip01(sentence_factor)

        length_balance = 1.0 - abs(min(avg_sentence_length, 45.0) - 20.0) / 20.0
        length_balance = self._clip01(length_balance)

        paragraph_count = len([block for block in answer.split("\n") if block.strip()])
        bullet_count = len(re.findall(r"(^|\n)\s*[-*•]\s+", answer))
        formatting_factor = min(1.0, (paragraph_count + bullet_count) / 4.0)

        score = 100.0 * (
            0.40 * parse_factor
            + 0.25 * sentence_factor
            + 0.20 * length_balance
            + 0.15 * formatting_factor
        )

        why = (
            f"Sentences={sentence_count}, parse-valid sentences={parse_valid_sentences}, "
            f"avg sentence length={avg_sentence_length:.1f}, formatting blocks={paragraph_count + bullet_count}."
        )
        return score, why

    def _score_completeness(self, question_doc: Doc, answer_doc: Doc, answer: str) -> Tuple[float, str]:
        """Compare answer coverage against expected subtopics extracted from the question."""
        expected_subtopics = self._extract_expected_subtopics(question_doc)
        if not expected_subtopics:
            expected_subtopics = self._extract_terms(question_doc.text)

        coverage_hits = 0
        for concept in expected_subtopics:
            if self._concept_is_covered(concept, answer_doc, answer):
                coverage_hits += 1

        coverage_ratio = coverage_hits / max(len(expected_subtopics), 1)
        sentence_factor = min(1.0, len(list(answer_doc.sents)) / 6.0)
        score = 100.0 * (0.80 * coverage_ratio + 0.20 * sentence_factor)

        why = (
            f"Covered {coverage_hits} of {len(expected_subtopics)} expected subtopics "
            f"(coverage={coverage_ratio:.2f})."
        )
        return score, why

    def _score_accuracy(
        self,
        answer: str,
        question: str,
        reference_answer: str,
        answer_doc: Doc,
        reference_doc: Optional[Doc],
    ) -> Tuple[float, str]:
        """Estimate correctness from semantic agreement plus contradiction penalties."""
        if reference_answer:
            st_similarity = self._semantic_similarity(answer, reference_answer)
            bert_similarity = self._bert_similarity(answer, reference_answer)
            base = 100.0 * self._clip01(0.60 * st_similarity + 0.40 * bert_similarity)
            contradiction_penalty, contradiction_notes = self._contradiction_penalty(
                answer_doc,
                reference_doc,
                answer,
                reference_answer,
            )
            score = max(0.0, base - contradiction_penalty)
            why = (
                f"Reference similarity(st)={st_similarity:.2f}, similarity(bert)={bert_similarity:.2f}, "
                f"contradiction penalty={contradiction_penalty:.1f}. {contradiction_notes}"
            )
            return score, why

        qa_similarity = self._semantic_similarity(question, answer)
        factual_density = min(1.0, len(self._extract_terms(answer)) / 30.0)
        score = 100.0 * (0.70 * qa_similarity + 0.30 * factual_density)
        why = (
            "No reference answer supplied; used question-answer semantic match and factual-term density. "
            f"qa_similarity={qa_similarity:.2f}, factual_density={factual_density:.2f}."
        )
        return score, why

    def _contradiction_penalty(
        self,
        answer_doc: Doc,
        reference_doc: Optional[Doc],
        answer: str,
        reference: str,
    ) -> Tuple[float, str]:
        """Apply penalties for negation conflicts and opposing concept pairs."""
        if reference_doc is None:
            return 0.0, ""

        answer_text = answer.lower()
        reference_text = reference.lower()

        negation_conflicts = 0
        reference_key_terms = self._extract_terms(reference)
        for term in list(reference_key_terms)[:18]:
            if term in answer_text and term in reference_text:
                ref_negated = f"not {term}" in reference_text or f"no {term}" in reference_text
                ans_negated = f"not {term}" in answer_text or f"no {term}" in answer_text
                if ref_negated != ans_negated:
                    negation_conflicts += 1

        opposing_claims = 0
        for left, right in self._contradiction_pairs:
            left_in_ref = left in reference_text
            right_in_ref = right in reference_text
            left_in_ans = left in answer_text
            right_in_ans = right in answer_text
            if (left_in_ref and right_in_ans) or (right_in_ref and left_in_ans):
                opposing_claims += 1

        dependency_conflicts = 0
        for token in answer_doc:
            if token.dep_ == "neg" and token.head.lemma_ in {"improve", "reduce", "increase", "scale", "optimize"}:
                dependency_conflicts += 1

        penalty = min(35.0, negation_conflicts * 6.0 + opposing_claims * 7.0 + dependency_conflicts * 2.0)
        notes = (
            f"negation conflicts={negation_conflicts}, opposing claims={opposing_claims}, "
            f"negated technical assertions={dependency_conflicts}."
        )
        return penalty, notes

    def _extract_expected_subtopics(self, question_doc: Doc) -> Set[str]:
        """Extract likely scoring subtopics from noun chunks, entities, and key technical tokens."""
        subtopics: Set[str] = set()

        try:
            for chunk in question_doc.noun_chunks:
                phrase = chunk.text.strip().lower()
                if len(phrase) > 3 and phrase not in self._stop_words:
                    subtopics.add(phrase)
        except Exception:
            # noun_chunks requires parser; blank spaCy fallback does not provide it
            pass

        for entity in question_doc.ents:
            if len(entity.text.strip()) > 2:
                subtopics.add(entity.text.strip().lower())

        for token in question_doc:
            if token.is_alpha and token.pos_ in {"NOUN", "PROPN"}:
                lemma = token.lemma_.lower()
                if len(lemma) > 3 and lemma not in self._stop_words:
                    subtopics.add(lemma)

        return {s for s in subtopics if len(s) <= 45}

    def _concept_is_covered(self, concept: str, answer_doc: Doc, answer_text: str) -> bool:
        """Detect if a concept appears lexically or semantically in the candidate answer."""
        lowered_answer = answer_text.lower()
        if concept in lowered_answer:
            return True

        concept_tokens = set(self._extract_terms(concept))
        answer_tokens = set(self._extract_terms(answer_text))
        if concept_tokens and len(concept_tokens.intersection(answer_tokens)) / len(concept_tokens) >= 0.6:
            return True

        if not concept_tokens:
            return False

        sent_texts = [sent.text for sent in answer_doc.sents if sent.text.strip()]
        if not sent_texts:
            return False

        if self._embedding_model is None:
            return False

        embeddings = self._embedding_model.encode([concept] + sent_texts, convert_to_numpy=True, normalize_embeddings=True)
        concept_vec = embeddings[0]
        sent_vecs = embeddings[1:]
        similarities = np.dot(sent_vecs, concept_vec)
        return float(np.max(similarities)) >= 0.55

    def _extract_words(self, text: str) -> List[str]:
        """Tokenize broad technical words while preserving useful symbols like C++ and O(n)."""
        return [token.lower() for token in self._word_pattern.findall(text)]

    def _extract_terms(self, text: str) -> Set[str]:
        """Extract meaningful concepts by removing stop words, short tokens, and pure numerics."""
        terms = set()
        for token in self._extract_words(text):
            if token in self._stop_words or token.isdigit() or len(token) < 3:
                continue
            terms.add(token)
        return terms

    def _semantic_similarity(self, text_a: str, text_b: str) -> float:
        """Compute cosine similarity with sentence-transformer embeddings."""
        if not text_a.strip() or not text_b.strip():
            return 0.0

        if self._embedding_model is None:
            terms_a = self._extract_terms(text_a)
            terms_b = self._extract_terms(text_b)
            if not terms_a or not terms_b:
                return 0.0
            return len(terms_a.intersection(terms_b)) / len(terms_a.union(terms_b))

        embeddings = self._embedding_model.encode([text_a, text_b], convert_to_numpy=True, normalize_embeddings=True)
        return self._clip01(float(np.dot(embeddings[0], embeddings[1])))

    def _bert_similarity(self, text_a: str, text_b: str) -> float:
        """Compute BERT CLS embedding similarity as a second semantic signal."""
        if not text_a.strip() or not text_b.strip():
            return 0.0

        if self._tokenizer is None or self._bert_model is None:
            # If BERT cannot load, fall back to sentence-level similarity.
            return self._semantic_similarity(text_a, text_b)

        emb_a = self._bert_cls_embedding(text_a)
        emb_b = self._bert_cls_embedding(text_b)
        denom = float(np.linalg.norm(emb_a) * np.linalg.norm(emb_b))
        if denom <= 1e-12:
            return 0.0
        cosine = float(np.dot(emb_a, emb_b) / denom)
        return self._clip01((cosine + 1.0) / 2.0)

    def _bert_cls_embedding(self, text: str) -> np.ndarray:
        """Generate a pooled CLS representation using bert-base-uncased."""
        if self._tokenizer is None or self._bert_model is None:
            return np.zeros((768,), dtype=np.float32)

        inputs = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=256,
        )
        with torch.no_grad():
            outputs = self._bert_model(**inputs)
        return outputs.last_hidden_state[:, 0, :].squeeze(0).cpu().numpy()

    def _build_weaknesses(self, metric_scores: Dict[str, float], explanations: Dict[str, str]) -> List[str]:
        """Return prioritized weakness statements for low-scoring dimensions."""
        thresholds = [
            ("depth", "Add deeper layered explanation with internals and trade-offs."),
            ("structure", "Improve answer organization with clearer sentence flow and sections."),
            ("relevance", "Stay closer to the asked question and avoid off-topic details."),
            ("accuracy", "Correct technical claims and align with accepted mechanisms."),
            ("specificity", "Include concrete technical terminology, algorithms, and constraints."),
            ("reasoning", "Explain causal logic explicitly using why/how statements."),
            ("completeness", "Cover more expected subtopics from the question."),
        ]

        weaknesses = []
        for metric, guidance in thresholds:
            if metric_scores[metric] < 65:
                weaknesses.append(f"{metric}: {guidance} Signal: {explanations[metric]}")

        if not weaknesses:
            weaknesses.append("No major weaknesses detected; refine precision and depth for an even stronger answer.")

        return weaknesses[:4]

    @staticmethod
    def _load_spacy_pipeline() -> spacy.language.Language:
        """Load spaCy parser with graceful fallback when model is unavailable."""
        try:
            return spacy.load("en_core_web_sm")
        except OSError:
            nlp = spacy.blank("en")
            if "sentencizer" not in nlp.pipe_names:
                nlp.add_pipe("sentencizer")
            return nlp

    @staticmethod
    def _clip01(value: float) -> float:
        """Clamp value into [0, 1] interval."""
        return max(0.0, min(1.0, value))

    @staticmethod
    def _round_score(value: float) -> float:
        """Normalize and round metric scores into [0, 100]."""
        return round(max(0.0, min(100.0, value)), 2)


# Singleton service for FastAPI dependency-style imports.
evaluation_service = EvaluationService()


def evaluate_answer(question: str, answer: str) -> Dict[str, object]:
    """Convenience function requested by prompt: evaluate_answer(question, answer) -> dict."""
    return evaluation_service._evaluate_sync(
        question=question,
        answer=answer,
        reference_answer="",
        topic="",
    )
