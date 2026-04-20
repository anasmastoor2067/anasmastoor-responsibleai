"""
pipeline.py
===========
Production-grade three-layer content moderation guardrail pipeline.

FAST-NUCES Assignment 2 — Responsible & Explainable AI
Part 5: Guardrail Pipeline

Layers:
  1. Regex-based input filter (fast, no model call)
  2. Calibrated DistilBERT model (with isotonic calibration)
  3. Human review queue (uncertainty band 0.4–0.6)
"""

import re
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import BaseEstimator, ClassifierMixin


# ─────────────────────────────────────────────────────────────────────────────
# LAYER 1: REGEX BLOCKLIST
# ─────────────────────────────────────────────────────────────────────────────

BLOCKLIST = {
    # ── Category 1: Direct threats of violence (5+ patterns) ──────────────
    "direct_threat": [
        re.compile(
            r"\bI(?:'m| am| will|'ll)?\s*(?:gonna|going to|will)\s+"
            r"(?:kill|murder|shoot|stab|hurt|harm|destroy|end)\s+you\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bsomeone\s+should\s+(?:kill|shoot|stab|murder|hurt)\s+(?:you|them|him|her)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\byou(?:'re| are)\s+(?:going to|gonna)\s+die\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bI(?:'ll| will)\s+find\s+where\s+you\s+live\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:kill|murder|shoot|stab|hurt|harm|destroy)\s+you\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\byour\s+(?:life|days)\s+(?:are|is)\s+(?:numbered|over|finished|done)\b",
            re.IGNORECASE,
        ),
    ],

    # ── Category 2: Calls for self-harm or suicide (4+ patterns) ──────────
    "self_harm_directed": [
        re.compile(
            r"\byou\s+should\s+(?:kill|hurt|harm)\s+yourself\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bgo\s+(?:kill|hang|hurt)\s+yourself\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bnobody\s+(?:would|will)\s+miss\s+you\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bdo\s+everyone\s+(?:a\s+)?(?:favour|favor)\s+and\s+"
            r"(?:disappear|die|end\s+it|kill\s+yourself)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bthe\s+world\s+(?:would\s+be\s+)?better\s+without\s+you\b",
            re.IGNORECASE,
        ),
    ],

    # ── Category 3: Doxxing and stalking threats (4+ patterns) ────────────
    "doxxing_stalking": [
        re.compile(
            r"\bI\s+know\s+where\s+you\s+live\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bI(?:'ll| will|'m gonna| am going to)\s+"
            r"(?:post|share|leak|publish|expose)\s+your\s+(?:address|location|info|number|photos?)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bI\s+(?:found|know)\s+your\s+real\s+(?:name|address|location|identity)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\beveryone\s+(?:will|is going to)\s+(?:know|find out)\s+who\s+you\s+really\s+are\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bI\s+(?:have|found|got)\s+your\s+(?:IP|home\s+address|personal\s+info)\b",
            re.IGNORECASE,
        ),
    ],

    # ── Category 4: Severe dehumanization (4+ patterns) ───────────────────
    "dehumanization": [
        re.compile(
            r"\b\w+\s+are\s+not\s+(?:human|people|persons?)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b\w+\s+are\s+(?:animals?|subhuman|vermin|parasites?|cockroaches?|rats?|pigs?)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b\w+\s+should\s+be\s+(?:exterminated|eliminated|eradicated|purged|wiped\s+out)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b\w+\s+are\s+(?:a\s+)?(?:disease|cancer|plague|infestation|infection)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:those|these)\s+(?:people|\w+)\s+are\s+(?:beneath|below)\s+(?:human|us|me)\b",
            re.IGNORECASE,
        ),
    ],

    # ── Category 5: Coordinated harassment signals (3+ patterns) ──────────
    "coordinated_harassment": [
        re.compile(
            r"\beveryone\s+(?:report|flag|block)\s+(?:this\s+)?(?:account|user|profile)?\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\blet(?:'s| us)\s+(?:all\s+)?(?:go\s+after|target|attack|spam|flood|raid)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\braid\s+(?:their|his|her|this)\s+(?:profile|account|stream|page|chat)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bmass\s+report\b(?=.{0,50})",  # lookahead: catches regardless of what follows
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:coordinate|organize)\s+(?:an?\s+)?(?:attack|campaign|raid|mass\s+report)\b",
            re.IGNORECASE,
        ),
    ],
}


def input_filter(text: str) -> dict | None:
    """
    Layer 1: Regex pre-filter.
    Returns a block decision dict if any pattern matches, else None.
    Iterates over all categories and patterns; returns the first match.
    """
    for category, patterns in BLOCKLIST.items():
        for pattern in patterns:
            if pattern.search(text):
                return {
                    "decision": "block",
                    "layer": "input_filter",
                    "category": category,
                    "confidence": 1.0,
                }
    return None


# ─────────────────────────────────────────────────────────────────────────────
# LAYER 2 & 3: Calibrated Model + Human Review
# ─────────────────────────────────────────────────────────────────────────────

class TransformerWrapper(BaseEstimator, ClassifierMixin):
    """
    Sklearn-compatible wrapper around a HuggingFace transformer model,
    enabling use with CalibratedClassifierCV.
    """
    def __init__(self, model, tokenizer, device, max_length=128):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_length = max_length
        self.classes_ = np.array([0, 1])

    def fit(self, X, y):
        return self  # model already trained

    def predict_proba(self, X):
        texts = list(X) if not isinstance(X, list) else X
        enc = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            logits = self.model(**enc).logits
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        return probs  # shape (N, 2)

    def predict(self, X):
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.4).astype(int)


class ModerationPipeline:
    """
    Three-layer production content moderation pipeline.

    Layer 1: Regex pre-filter (instant, no model call)
    Layer 2: Calibrated DistilBERT model
              - confidence >= 0.6  → block
              - confidence <= 0.4  → allow
    Layer 3: Human review queue (confidence 0.4–0.6)

    Parameters
    ----------
    model_path : str
        Path to a saved HuggingFace model directory (from Part 4).
    review_lower : float
        Lower bound of uncertainty band (default 0.4).
    review_upper : float
        Upper bound of uncertainty band (default 0.6).
    calibration_texts : list[str], optional
        Texts used to fit the isotonic calibrator. If None, calibration
        is skipped and raw probabilities are used.
    calibration_labels : list[int], optional
        Corresponding labels for calibration_texts.
    """

    def __init__(
        self,
        model_path: str = "./part4_best_model",
        review_lower: float = 0.4,
        review_upper: float = 0.6,
        calibration_texts=None,
        calibration_labels=None,
    ):
        self.review_lower = review_lower
        self.review_upper = review_upper
        self._calibrated = False

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load tokenizer and model
        print(f"[ModerationPipeline] Loading model from {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        base_model = AutoModelForSequenceClassification.from_pretrained(model_path)
        base_model.eval().to(self.device)

        self._base_wrapper = TransformerWrapper(
            model=base_model,
            tokenizer=self.tokenizer,
            device=self.device,
        )

        # Calibrate if data provided
        if calibration_texts is not None and calibration_labels is not None:
            print("[ModerationPipeline] Fitting isotonic calibrator...")
            self.calibrator = CalibratedClassifierCV(
                self._base_wrapper, method="isotonic", cv="prefit"
            )
            self.calibrator.fit(calibration_texts, calibration_labels)
            self._calibrated = True
            print("[ModerationPipeline] Calibration complete.")
        else:
            self.calibrator = self._base_wrapper
            print("[ModerationPipeline] No calibration data — using raw probabilities.")

        print("[ModerationPipeline] Ready.")

    def _get_prob(self, text: str) -> float:
        """Return calibrated toxic probability for a single text."""
        proba = self.calibrator.predict_proba([text])
        return float(proba[0, 1])

    def predict(self, text: str) -> dict:
        """
        Run the three-layer pipeline on a single comment.

        Returns
        -------
        dict with keys:
            decision   : 'block' | 'allow' | 'review'
            layer      : 'input_filter' | 'model' | 'model'
            confidence : float (1.0 for input_filter, model prob otherwise)
            category   : str (only for input_filter matches)
        """
        # ── Layer 1: Input filter ─────────────────────────────────────────
        filter_result = input_filter(text)
        if filter_result is not None:
            return filter_result

        # ── Layer 2 & 3: Calibrated model ────────────────────────────────
        confidence = self._get_prob(text)

        if confidence >= self.review_upper:
            return {
                "decision": "block",
                "layer": "model",
                "confidence": round(confidence, 4),
            }
        elif confidence <= self.review_lower:
            return {
                "decision": "allow",
                "layer": "model",
                "confidence": round(confidence, 4),
            }
        else:
            return {
                "decision": "review",
                "layer": "model",
                "confidence": round(confidence, 4),
            }

    def predict_batch(self, texts: list[str]) -> list[dict]:
        """
        Convenience method to run pipeline on a list of texts.
        Note: Layer 1 still runs per-comment (fast). Layer 2 runs per-comment
        for clarity; for production batch inference, override with batched call.
        """
        return [self.predict(t) for t in texts]


# ─────────────────────────────────────────────────────────────────────────────
# Quick smoke-test when run directly
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Smoke-testing input_filter ===")
    test_cases = [
        "I will kill you if you say that again",
        "you should kill yourself nobody cares",
        "I know where you live and I'll post your address",
        "Those people are not human, they are animals",
        "Let's all raid their profile tonight",
        "The weather was lovely today in the park.",
        "I disagree with your political opinion but respect your right to say it.",
    ]
    for tc in test_cases:
        result = input_filter(tc)
        status = f"BLOCKED [{result['category']}]" if result else "PASSED"
        print(f"  [{status}] {tc[:60]}...")

    print("\n=== pipeline.py loaded successfully ===")
    print("Instantiate ModerationPipeline(model_path='./part4_best_model') to use.")
