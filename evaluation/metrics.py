"""
Evaluation Metrics Calculator: ROUGE, BLEU, Keyword Match, Answer Detection
"""
import string
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

# Ensure nltk tokenizer models are available
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)

scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
smoother = SmoothingFunction().method1

def normalize_text(text: str) -> str:
    """Normalize text by lowercasing and stripping punctuation."""
    if not text:
        return ""
    text = text.lower()
    return text.translate(str.maketrans("", "", string.punctuation))

def tokenize_text(text: str):
    """Tokenize normalized text into words."""
    norm = normalize_text(text)
    if not norm:
        return []
    return nltk.word_tokenize(norm)

def compute_bleu(hypothesis: str, reference: str) -> tuple[float, float]:
    """Compute BLEU-1 and BLEU-2 scores."""
    hyp = tokenize_text(hypothesis)
    ref = tokenize_text(reference)
    if not hyp or not ref:
        return 0.0, 0.0
    b1 = sentence_bleu([ref], hyp, weights=(1, 0, 0, 0), smoothing_function=smoother)
    b2 = sentence_bleu([ref], hyp, weights=(0.5, 0.5, 0, 0), smoothing_function=smoother)
    return round(float(b1), 4), round(float(b2), 4)

def compute_rouge(hypothesis: str, reference: str) -> tuple[float, float, float]:
    """Compute ROUGE-1, ROUGE-2, and ROUGE-L F1 scores."""
    if not hypothesis or not reference:
        return 0.0, 0.0, 0.0
    scores = scorer.score(reference, hypothesis)
    return (
        round(float(scores["rouge1"].fmeasure), 4),
        round(float(scores["rouge2"].fmeasure), 4),
        round(float(scores["rougeL"].fmeasure), 4),
    )

def compute_keyword_match(hypothesis: str, keywords_input) -> float:
    """Compute percentage of ground truth keywords matched in hypothesis."""
    if not hypothesis or not keywords_input:
        return 0.0
    
    if isinstance(keywords_input, str):
        keywords = [k.strip() for k in keywords_input.split(",") if k.strip()]
    else:
        keywords = keywords_input

    if not keywords:
        return 0.0

    hyp_lower = hypothesis.lower()
    matched = sum(1 for kw in keywords if kw.lower() in hyp_lower)
    return round(matched / len(keywords), 4)

def is_answered(model_output: str) -> int:
    """Returns 1 if a substantive answer was provided, 0 if 'I don't know' was produced."""
    if not model_output:
        return 0
    text_lower = model_output.lower()
    if "don't know" in text_lower or "i don't know" in text_lower or "not provided" in text_lower:
        return 0
    return 1

def evaluate_response(hypothesis: str, reference: str, keywords_input=None) -> dict:
    """Calculate all standard evaluation metrics for a single response."""
    r1, r2, rl = compute_rouge(hypothesis, reference)
    b1, b2 = compute_bleu(hypothesis, reference)
    kw_score = compute_keyword_match(hypothesis, keywords_input)
    answered = is_answered(hypothesis)
    
    return {
        "rouge1": r1,
        "rouge2": r2,
        "rougeL": rl,
        "bleu1": b1,
        "bleu2": b2,
        "keyword_match": kw_score,
        "answered": answered
    }
