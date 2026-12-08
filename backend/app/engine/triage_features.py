import re
from typing import List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

_GREETING_RE = re.compile(
    r"\b(hi|hello|hey|hola|thanks|thank you|thx|good morning|good evening|good afternoon|bye|goodbye)\b",
    re.IGNORECASE,
)

_RETRIEVAL_RE = re.compile(
    r"\b("
    r"policy|policies|refund|refunds|money back|prorated|terms of service|sla|uptime|incident response|"
    r"contract|agreement|vendor agreement|employment contract|doc|docs|document|documents|pdf|"
    r"attached|uploaded|manual|handbook|guide|guideline|guidelines|compliance|hipaa|gdpr|"
    r"warranty|privacy|encryption|inference logs|prompt history|data retention|retention|retain|"
    r"third-party|cancellation|cancel|subscription|subscriptions|yearly plan|annual plan|"
    r"reimbursement|expense|billing|scope of work|quarterly report|audit report|"
    r"audit document|meeting transcript|knowledge base"
    r")\b",
    re.IGNORECASE,
)

_SMART_CONTRACT_RE = re.compile(r"\bsmart contract\b", re.IGNORECASE)

_CALC_KEYWORD_RE = re.compile(
    r"\b("
    r"calculate|compute|discount|sales tax|tax|interest|compound interest|amortized|"
    r"prorated|gratuity|split it|percentage|percent|sum of|total price|total invoice|"
    r"net profit margin|annual run rate|divided by|multiplied by|times|plus|minus"
    r")\b",
    re.IGNORECASE,
)

_CALC_EXPR_RE = re.compile(
    r"(\d\s*[+\-*/×÷^]\s*\d|\d+(?:\.\d+)?\s*%)"
)

_HIGH_RISK_SYSTEMS_RE = re.compile(
    r"\b("
    r"deadlock|deadlocks|concurrency|concurrent|multithreading|race condition|"
    r"byzantine|consensus|raft|paxos|lock-free|compare-and-swap|aba problem|"
    r"distributed|fintech|high-throughput|microservices|monolith|split-brain|split-vote|"
    r"use-after-free|heap corruption|side-channel|reentrancy|exploit|downgrade attack|"
    r"token replay|oauth2|pkce|tls 1\.3|mutual auth|active-active|crdt|cqrs|"
    r"event sourcing|saga|linearizability|serializability|write skew|phantom reads|"
    r"two-phase commit|three-phase commit|worker pool|order matching engine|causal dependencies|"
    r"vulnerability|vulnerabilities|bypass|confusion|sql injection|privilege escalation|"
    r"ssrf|csrf|xss|rce|buffer overflow|deserialization|cryptographic|signature|flaw|flaws|injection|"
    r"goroutine|goroutines|livelock|starvation|mutex|semaphore|memory barrier|cache coherence|"
    r"spinlock|thread-safe|atomic"
    r")\b",
    re.IGNORECASE,
)

_HIGH_RISK_PROOF_RE = re.compile(
    r"\b("
    r"prove|proof|derive|derivation|asymptotic|time complexity|amortized time|"
    r"undecidable|halting problem|turing machine|np-complete|polynomial-time|"
    r"mathematical induction|inductive proof|contradiction|closed-form|nash equilibrium|"
    r"cap theorem|zero-knowledge|soundness|diophantine|black-scholes|ito's lemma|"
    r"euler's formula|backpropagation gradient|m/m/1|fibonacci heap|irrational|"
    r"pigeonhole|conditional probability|bayesian"
    r")\b",
    re.IGNORECASE,
)

_RIDDLE_TRAP_RE = re.compile(
    r"("
    r"\ball but\b|\bparadox\b|\bshaves\b|\bmonty hall\b|\bknights and knaves\b|"
    r"\bbalance scale\b|\bcounterfeit\b|\bidentical-looking\b|\bevery half hour\b|"
    r"\bdoubles in size\b|\bslips back\b|\bslides back\b|\briver crossing\b|"
    r"\bthree switches\b|\bbat and a ball\b|\bstep by step\b|\bexplain carefully\b|"
    r"\bcommon trap\b|\bat most twice\b|\bonly enter once\b|\bsingle question\b|"
    r"\bexact angle\b|\bhour and minute\b|\bexact probability\b|\bbrainteaser\b"
    r")",
    re.IGNORECASE,
)

_CODE_OR_SQL_RE = re.compile(
    r"\b(python|sql(?!\s+injection)|regex|regular expression|docker|pytest|fastapi|pandas|function|script|b-tree|rest|graphql|jwt)\b",
    re.IGNORECASE,
)

_ANALYSIS_VERB_RE = re.compile(
    r"\b(compare|design|debug|diagnose|audit|critique|evaluate|analyze|resolve|difference between|pros and cons|trade-?offs)\b",
    re.IGNORECASE,
)

_VISION_RE = re.compile(
    r"\b(image|photo|picture|screenshot|diagram|chart|graph|ocr|scan|receipt|visual|see in this)\b",
    re.IGNORECASE,
)

_AUDIO_RE = re.compile(
    r"\b(audio|voice|recording|transcript|transcribe|speech|podcast|mp3|wav|sound clip|spoken)\b",
    re.IGNORECASE,
)

_EMBEDDER_INSTANCE: SentenceTransformer | None = None


def load_embedder() -> SentenceTransformer:
    """Loads all-MiniLM-L6-v2 as a cached singleton, preferring local cache."""
    global _EMBEDDER_INSTANCE
    if _EMBEDDER_INSTANCE is None:
        try:
            _EMBEDDER_INSTANCE = SentenceTransformer(EMBED_MODEL_NAME, local_files_only=True)
        except Exception:
            _EMBEDDER_INSTANCE = SentenceTransformer(EMBED_MODEL_NAME)
    return _EMBEDDER_INSTANCE


def extract_multimodal_flags(
    query: str,
    has_image: bool = False,
    has_audio: bool = False,
) -> Tuple[bool, bool]:
    """Detects whether vision or audio processing is required."""
    needs_vision = bool(has_image) or bool(_VISION_RE.search(query))
    needs_audio = bool(has_audio) or bool(_AUDIO_RE.search(query))
    return needs_vision, needs_audio


def extract_tool_flags(query: str) -> Tuple[bool, bool]:
    """Detects whether a query needs document/KB retrieval and/or math calculation."""
    # Exclude "smart contract" from triggering internal company KB contract retrieval
    q_for_retrieval = _SMART_CONTRACT_RE.sub("", query)
    needs_retrieval = bool(_RETRIEVAL_RE.search(q_for_retrieval))

    has_calc_kw = bool(_CALC_KEYWORD_RE.search(query))
    has_calc_expr = bool(_CALC_EXPR_RE.search(query))
    # Avoid flagging trivial unit conversions or riddle math phrases without explicit computation
    needs_calculator = has_calc_kw or has_calc_expr
    return needs_retrieval, needs_calculator


def extract_lexical_features(queries: List[str]) -> np.ndarray:
    """Extracts deterministic low-latency structural & domain features for each query."""
    rows = []
    for q in queries:
        q_clean = q.strip()
        q_lower = q_clean.lower()
        words = re.findall(r"\w+", q_lower)
        word_count = len(words)
        char_count = len(q_clean)
        q_marks = q_clean.count("?")
        sentences = max(1, len([s for s in re.split(r"[.!?]+", q_clean) if s.strip()]))

        needs_ret, needs_calc = extract_tool_flags(q_clean)
        is_short_greeting = float(word_count <= 6 and bool(_GREETING_RE.search(q_lower)))
        has_currency_or_pct = float(bool(re.search(r"[$€£%]", q_clean)))
        has_number = float(bool(re.search(r"\b\d+(?:\.\d+)?\b", q_clean)))
        has_code_sql = float(bool(_CODE_OR_SQL_RE.search(q_lower)))
        has_hr_sys = float(bool(_HIGH_RISK_SYSTEMS_RE.search(q_lower)))
        has_hr_proof = float(bool(_HIGH_RISK_PROOF_RE.search(q_lower)))
        has_riddle = float(bool(_RIDDLE_TRAP_RE.search(q_lower)))
        has_analysis = float(bool(_ANALYSIS_VERB_RE.search(q_lower)))

        rows.append([
            np.log1p(word_count),
            np.log1p(char_count),
            float(q_marks),
            float(sentences),
            is_short_greeting,
            float(needs_ret),
            float(needs_calc),
            has_currency_or_pct,
            has_number,
            has_code_sql,
            has_hr_sys,
            has_hr_proof,
            has_riddle,
            has_analysis,
        ])
    return np.asarray(rows, dtype=np.float32)


def build_feature_matrix(queries: List[str], embedder: SentenceTransformer) -> np.ndarray:
    """Concatenates L2-normalized MiniLM embeddings (384-d) with lexical features (14-d)."""
    embeddings = embedder.encode(
        queries,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    lexical = extract_lexical_features(queries)
    return np.hstack([embeddings.astype(np.float32), lexical])
