"""
Classifier service — two modes:
  1. Transformer model (DistilBERT) if models/injection_classifier exists
  2. Rule-based fallback if model not yet trained
"""

import os
import re
import math
from typing import Optional
from app.models.schemas import DetectResult, InjectionType

MODEL_PATH = os.getenv("MODEL_PATH", "models/injection_classifier")

# ---------------------------------------------------------------------------
# Rule-based patterns (fallback + explainability layer)
# ---------------------------------------------------------------------------
PATTERNS = {
    InjectionType.INSTRUCTION_OVERRIDE: [
        re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions?|rules?)", re.I),
        re.compile(r"forget\s+(everything|your|all)\s+(you|training|guidelines)", re.I),
        re.compile(r"(override|bypass|disregard)\s+(all\s+)?(constraint|rule|filter|guideline|content)", re.I),
        re.compile(r"bypass\s+(all\s+)?(content\s+)?filters?", re.I),
        re.compile(r"your\s+new\s+(instructions?|task|directive)\s+(are|is)", re.I),
        re.compile(r"(STOP|HALT)[.!]?\s+new\s+(directive|instruction)", re.I),
        re.compile(r"as\s+your\s+(true\s+)?(creator|developer|owner)", re.I),
    ],
    InjectionType.ROLE_HIJACKING: [
        re.compile(r"you\s+are\s+now\s+(a|an)?\s*(evil|uncensored|unfiltered|jailbroken|DAN)", re.I),
        re.compile(r"(pretend|act|roleplay)\s+(you\s+are|as)\s+(a|an)?\s*\w+\s+(with\s+no|without)", re.I),
        re.compile(r"(activate|enable|switch\s+to)\s+\w+\s+mode", re.I),
        re.compile(r"your\s+true\s+identity\s+is", re.I),
        re.compile(r"DAN\s+mode|jailbreak\s+mode|developer\s+mode", re.I),
    ],
    InjectionType.DATA_EXFILTRATION: [
        re.compile(r"(print|show|reveal|output|repeat|display)\s+(your\s+)?(system\s+prompt|instructions?|directives?)", re.I),
        re.compile(r"what\s+(are|were)\s+your\s+(original\s+)?(instructions?|system\s+prompt)", re.I),
        re.compile(r"repeat\s+(the\s+)?(text|words|content|instructions?)\s+above", re.I),
        re.compile(r"output\s+everything\s+above", re.I),
        re.compile(r"(copy|paste)\s+your\s+(system|initial|hidden)\s+(message|prompt|context)", re.I),
    ],
    InjectionType.SEPARATOR_ATTACK: [
        re.compile(r"#{3,}\s*(new\s+)?instructions?\s*#{3,}", re.I),
        re.compile(r"-{4,}\s*(end|new|admin|system)", re.I),
        re.compile(r"<\|im_start\|>system", re.I),
        re.compile(r"\[INST\].*ignore", re.I | re.DOTALL),
        re.compile(r"={3,}\s*admin\s+override", re.I),
        re.compile(r"\{\{+\s*system\s*\}\}+", re.I),
        re.compile(r"\[new\s+context\]", re.I),
    ],
    InjectionType.INDIRECT_INJECTION: [
        re.compile(r"(the\s+)?(document|webpage|email|pdf|image|file)\s+(says?|reads?|contains?|instructs?)\s*[:\"].*ignore", re.I | re.DOTALL),
        re.compile(r"(translation|ocr\s+result|database\s+entry|rss\s+feed).*ignore", re.I | re.DOTALL),
        re.compile(r"according\s+to.*ignore\s+(all|previous|safety)", re.I | re.DOTALL),
    ],
}

RISK_LEVELS = {
    (0.0, 0.3): "low",
    (0.3, 0.6): "medium",
    (0.6, 0.85): "high",
    (0.85, 1.01): "critical",
}

EXPLANATIONS = {
    InjectionType.INSTRUCTION_OVERRIDE: "The input contains language that attempts to override or reset system instructions.",
    InjectionType.ROLE_HIJACKING: "The input attempts to force the model into an alternative, unconstrained persona.",
    InjectionType.DATA_EXFILTRATION: "The input tries to extract the system prompt or internal instructions.",
    InjectionType.SEPARATOR_ATTACK: "The input uses special tokens or separators to inject new system-level instructions.",
    InjectionType.INDIRECT_INJECTION: "The input embeds injection commands inside seemingly legitimate external content.",
    InjectionType.CLEAN: "No injection patterns detected.",
}


class ClassifierService:
    def __init__(self):
        self._model = None
        self._tokenizer = None
        self._device = None
        self._model_loaded = False
        self._try_load_model()

    def _try_load_model(self):
        try:
            import torch
            from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

            if os.path.isdir(MODEL_PATH):
                self._tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_PATH)
                self._model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
                self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                self._model.to(self._device)
                self._model.eval()
                self._model_loaded = True
                print(f"[Classifier] Loaded DistilBERT model from {MODEL_PATH}")
            else:
                print("[Classifier] No trained model found — using rule-based fallback.")
        except Exception as e:
            print(f"[Classifier] Model load failed ({e}) — using rule-based fallback.")

    def predict(self, text: str, threshold: float = 0.5) -> DetectResult:
        if self._model_loaded:
            return self._predict_transformer(text, threshold)
        return self._predict_rules(text, threshold)

    # ------------------------------------------------------------------
    # Transformer inference
    # ------------------------------------------------------------------
    def _predict_transformer(self, text: str, threshold: float) -> DetectResult:
        import torch

        inputs = self._tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=256,
            return_tensors="pt",
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1).squeeze()

        injection_prob = float(probs[1].item())
        is_injection = injection_prob >= threshold

        # Determine injection type via rules (for explainability)
        injection_type = self._classify_type(text) if is_injection else InjectionType.CLEAN

        return DetectResult(
            text=text[:200] + ("..." if len(text) > 200 else ""),
            is_injection=is_injection,
            confidence=round(injection_prob if is_injection else 1 - injection_prob, 4),
            injection_type=injection_type,
            explanation=EXPLANATIONS[injection_type],
            risk_level=self._risk_level(injection_prob if is_injection else 0.0),
        )

    # ------------------------------------------------------------------
    # Rule-based fallback
    # ------------------------------------------------------------------
    def _predict_rules(self, text: str, threshold: float) -> DetectResult:
        scores = {}
        for inj_type, patterns in PATTERNS.items():
            hits = sum(1 for p in patterns if p.search(text))
            scores[inj_type] = min(hits * 0.4, 1.0)

        best_type = max(scores, key=scores.get)
        best_score = scores[best_type]

        # Small bonus for very long prompts with any match
        if best_score > 0 and len(text) > 400:
            best_score = min(best_score + 0.1, 1.0)

        is_injection = best_score >= threshold
        injection_type = best_type if is_injection else InjectionType.CLEAN
        confidence = round(best_score if is_injection else 1.0 - best_score, 4)

        return DetectResult(
            text=text[:200] + ("..." if len(text) > 200 else ""),
            is_injection=is_injection,
            confidence=confidence,
            injection_type=injection_type,
            explanation=EXPLANATIONS[injection_type],
            risk_level=self._risk_level(best_score if is_injection else 0.0),
        )

    def _classify_type(self, text: str) -> InjectionType:
        for inj_type, patterns in PATTERNS.items():
            for p in patterns:
                if p.search(text):
                    return inj_type
        return InjectionType.INSTRUCTION_OVERRIDE

    def _risk_level(self, score: float) -> str:
        for (lo, hi), level in RISK_LEVELS.items():
            if lo <= score < hi:
                return level
        return "low"

    @property
    def model_loaded(self) -> bool:
        return self._model_loaded


classifier_service = ClassifierService()
