import ast
import base64
import io
import math
import operator
import os
import re
import time
from typing import Dict, List, Optional, Tuple

import litellm
import numpy as np
from litellm import completion, transcription
from PIL import Image

from app.core.config import MODELS
from app.engine.triage_features import load_embedder

litellm.suppress_debug_info = True
litellm.drop_params = True

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_SAFE_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "round": round,
    "abs": abs,
    "pow": pow,
    "min": min,
    "max": max,
}


# ----------------- 1. SEMANTIC RAG -----------------
def _chunk_text(text: str, chunk_size: int = 450, overlap: int = 80) -> List[str]:
    """Splits document text into overlapping semantic chunks."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\n", text) if p.strip()]
    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            start = 0
            while start < len(para):
                end = min(len(para), start + chunk_size)
                chunks.append(para[start:end].strip())
                if end == len(para):
                    break
                start = max(0, end - overlap)
        elif len(current) + len(para) + 1 <= chunk_size:
            current = f"{current}\n{para}".strip() if current else para
        else:
            if current:
                chunks.append(current.strip())
            current = para

    if current:
        chunks.append(current.strip())

    return chunks


def search_docs(
    query: str,
    document_text: Optional[str] = None,
    document_name: Optional[str] = None,
    top_k: int = 4,
) -> dict:
    """Semantic vector retrieval over uploaded document chunks or local knowledge_base.txt."""
    start_time = time.perf_counter()

    has_uploaded = bool(document_text and document_text.strip())
    if has_uploaded:
        source_label = document_name or "uploaded_document"
        raw_text = document_text or ""
    else:
        source_label = "local_knowledge_base"
        kb_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "data", "knowledge_base.txt")
        )
        raw_text = ""
        if os.path.exists(kb_path):
            with open(kb_path, "r", encoding="utf-8") as f:
                raw_text = f.read()

    chunks = _chunk_text(raw_text)
    if not chunks:
        result = "No relevant documents found."
        component = source_label
    else:
        embedder = load_embedder()
        texts = [query] + chunks
        vectors = embedder.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        q_vec = vectors[0]
        doc_vecs = vectors[1:]
        scores = np.dot(doc_vecs, q_vec)

        ranked_indices = np.argsort(-scores)[: min(top_k, len(chunks))]
        selected = [
            f"[{source_label} | Chunk {int(idx) + 1} | sim={float(scores[idx]):.2f}]\n{chunks[idx]}"
            for idx in ranked_indices
        ]
        result = "\n\n".join(selected)
        component = f"semantic_rag ({source_label})"

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    return {
        "component": component,
        "output": result,
        "latency_ms": latency_ms,
        "tokens": 0,
        "cost_usd": 0.0,
    }


# ----------------- 2. SAFE AST & WORD-MATH SOLVER -----------------
def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large.")
        return float(_SAFE_BINOPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
        return float(_SAFE_UNARYOPS[type(node.op)](_eval_ast_node(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_FUNCS.get(node.func.id)
        if fn is None or node.keywords:
            raise ValueError(f"Unsupported function: {node.func.id}")
        args = [_eval_ast_node(a) for a in node.args]
        return float(fn(*args))
    raise ValueError("Unsupported syntax in arithmetic expression.")


def _safe_eval_ast(expr: str) -> float:
    tree = ast.parse(expr.strip(), mode="eval")
    return _eval_ast_node(tree)


def _clean_num(raw: str) -> float:
    return float(raw.replace(",", "").replace("$", "").strip())


def _normalize_verbal_math(text: str) -> str:
    s = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    s = s.replace("$", "")
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", r"((\1 / 100.0) * \2)", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1 / 100.0)", s)
    s = re.sub(r"\bdivided by\b", "/", s)
    s = re.sub(r"\bmultiplied by\b|\btimes\b", "*", s)
    s = re.sub(r"\bplus\b", "+", s)
    s = re.sub(r"\bminus\b", "-", s)
    return s


def _solve_word_math(query: str) -> Optional[str]:
    q_norm = re.sub(r"(?<=\d),(?=\d)", "", query.lower())

    # 1. Compound interest: "$5,000 for 3 years at 6%"
    m_ci = re.search(
        r"compound interest.*?\$?(\d+(?:\.\d+)?).*?(\d+(?:\.\d+)?)\s*years?.*?(\d+(?:\.\d+)?)\s*%",
        q_norm,
    )
    if m_ci:
        p, t, rate = float(m_ci.group(1)), float(m_ci.group(2)), float(m_ci.group(3)) / 100.0
        final_amt = _safe_eval_ast(f"{p} * (1 + {rate}) ** {t}")
        interest = final_amt - p
        return f"Final Amount = {final_amt:,.2f} (Principal {p:,.2f} + Compound Interest {interest:,.2f})"

    # 2. Monthly amortized loan/server payment: "$12,000 ... over 36 months at 5% apr"
    m_amort = re.search(
        r"amortiz.*?\$?(\d+(?:\.\d+)?).*?(\d+)\s*months?.*?(\d+(?:\.\d+)?)\s*%",
        q_norm,
    )
    if m_amort:
        p, n, apr = float(m_amort.group(1)), int(m_amort.group(2)), float(m_amort.group(3)) / 100.0
        r = apr / 12.0
        monthly = p / n if r == 0 else _safe_eval_ast(f"{p} * {r} / (1 - (1 + {r}) ** (-{n}))")
        total_paid = monthly * n
        return f"Monthly Payment = {monthly:,.2f} (Total over {n} months = {total_paid:,.2f})"

    # 3. Quantity * unit price + optional tax/discount: "3 items at $45 each with 8% sales tax"
    m_qty = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:items?|units?|shirts?|tickets?|seats?|licenses?)\s*(?:at|for)\s*\$?(\d+(?:\.\d+)?)",
        q_norm,
    )
    if m_qty:
        qty, unit_price = float(m_qty.group(1)), float(m_qty.group(2))
        subtotal = _safe_eval_ast(f"{qty} * {unit_price}")
        m_tax = re.search(r"(\d+(?:\.\d+)?)\s*%\s*(?:sales\s*)?tax", q_norm)
        if m_tax:
            tax_rate = float(m_tax.group(1)) / 100.0
            total = _safe_eval_ast(f"{subtotal} * (1 + {tax_rate})")
            return f"Total = {total:,.2f} (Subtotal {subtotal:,.2f} + {m_tax.group(1)}% tax {subtotal * tax_rate:,.2f})"
        return f"Subtotal = {subtotal:,.2f}"

    # 4. Discount / "% off": "15% discount on $450 and add $35 shipping" / "30% off ... $120" / "25% off $800"
    m_disc = re.search(r"(\d+(?:\.\d+)?)\s*%\s*(?:discount|off)", q_norm)
    if m_disc:
        pct = float(m_disc.group(1))
        prices = [float(x) for x in re.findall(r"\$(\d+(?:\.\d+)?)", q_norm)]
        if not prices:
            all_nums = [float(x) for x in re.findall(r"\b\d+(?:\.\d+)?\b", q_norm)]
            prices = [n for n in all_nums if n != pct]
        if prices:
            base = prices[0]
            savings = _safe_eval_ast(f"{base} * ({pct} / 100.0)")
            after_disc = _safe_eval_ast(f"{base} - {savings}")
            extra_fees = sum(prices[1:]) if ("add" in q_norm or "plus" in q_norm or "shipping" in q_norm or "fee" in q_norm) else 0.0
            final_total = after_disc + extra_fees
            if extra_fees:
                return (
                    f"Final Total = {final_total:,.2f} "
                    f"(Discounted {base:,.2f} by {pct:g}% = {after_disc:,.2f}, plus {extra_fees:,.2f} fees; saved {savings:,.2f})"
                )
            return f"Discounted Total = {after_disc:,.2f} (Savings = {savings:,.2f} on {base:,.2f})"

    # 5. Tip / Gratuity / Tax + optional split N ways: "18% gratuity to a $142.50 dinner bill and split it 5 ways"
    m_tip = re.search(r"(\d+(?:\.\d+)?)\s*%\s*(?:tip|gratuity|tax)", q_norm)
    if m_tip:
        pct = float(m_tip.group(1))
        prices = [float(x) for x in re.findall(r"\$(\d+(?:\.\d+)?)", q_norm)]
        if not prices:
            all_nums = [float(x) for x in re.findall(r"\b\d+(?:\.\d+)?\b", q_norm)]
            prices = [n for n in all_nums if n != pct]
        if prices:
            bill = prices[0]
            tip_amt = _safe_eval_ast(f"{bill} * ({pct} / 100.0)")
            total = bill + tip_amt
            m_split = re.search(r"split(?:\s+it)?\s+(\d+)\s*ways?", q_norm)
            if m_split:
                ways = int(m_split.group(1))
                per_person = _safe_eval_ast(f"{total} / {ways}")
                return f"Total = {total:,.2f} (Tip {tip_amt:,.2f}); Split {ways} ways = {per_person:,.2f} per person"
            return f"Total = {total:,.2f} ({pct:g}% tip/tax = {tip_amt:,.2f} on {bill:,.2f})"

    # 6. Net profit margin: "revenue is $85,000 and costs are $54,400"
    if "margin" in q_norm and "revenue" in q_norm and "cost" in q_norm:
        nums = [float(x) for x in re.findall(r"\$(\d+(?:\.\d+)?)", q_norm)]
        if len(nums) >= 2 and nums[0] != 0:
            rev, cost = nums[0], nums[1]
            margin = _safe_eval_ast(f"(({rev} - {cost}) / {rev}) * 100.0")
            return f"Net Profit Margin = {margin:.2f}% (Profit = {rev - cost:,.2f} on Revenue {rev:,.2f})"

    # 7. Annual run rate: "monthly recurring revenue of $42,500"
    if "annual run rate" in q_norm or "arr" in q_norm:
        nums = [float(x) for x in re.findall(r"\$(\d+(?:\.\d+)?)", q_norm)]
        if nums:
            arr = _safe_eval_ast(f"{nums[0]} * 12")
            return f"Annual Run Rate (ARR) = {arr:,.2f} (12 x {nums[0]:,.2f})"

    # 8. Verbal & direct arithmetic expressions: "22% of 1500 minus 45", "480 divided by 12 multiplied by 1.15"
    normalized = _normalize_verbal_math(query)
    # Extract longest mathematical token sequence containing at least one operator
    expr_matches = re.findall(r"[\d\.\s\+\-\*\/\(\)]+", normalized)
    candidates = [
        m.strip()
        for m in expr_matches
        if any(c.isdigit() for c in m) and any(op in m for op in "+-*/")
    ]
    if candidates:
        best_expr = max(candidates, key=len)
        val = _safe_eval_ast(best_expr)
        formatted = f"{val:g}" if val.is_integer() else f"{val:,.4f}".rstrip("0").rstrip(".")
        return f"{best_expr} = {formatted}"

    return None


def run_calculator(expression: str) -> dict:
    """Solves direct arithmetic and multi-step word math deterministically via AST."""
    start_time = time.perf_counter()
    cost_usd = 0.0
    try:
        solved = _solve_word_math(expression)
        if solved is None:
            # LLM formula translation fallback -> deterministic Python AST evaluation
            resp = completion(
                model=MODELS["small"],
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Convert the user math question into a single pure Python arithmetic expression "
                            "using only numbers, +, -, *, /, **, and parentheses. Return ONLY the expression."
                        ),
                    },
                    {"role": "user", "content": expression},
                ],
                temperature=0.0,
            )
            cost_usd = float(getattr(resp, "_hidden_params", {}).get("response_cost", 0.0) or 0.00002)
            formula = (resp.choices[0].message.content or "").strip().strip("`")
            val = _safe_eval_ast(formula)
            formatted = f"{val:g}" if val.is_integer() else f"{val:,.4f}".rstrip("0").rstrip(".")
            result = f"{formula} = {formatted}"
        else:
            result = solved
    except Exception as e:
        result = f"Calculation error: {e}"

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    return {
        "component": "ast_math_engine",
        "output": result,
        "latency_ms": latency_ms,
        "tokens": 0,
        "cost_usd": cost_usd,
    }


# ----------------- 3. MULTIMODAL TOOLS (VISION & AUDIO) -----------------
def analyze_image(
    query: str,
    image_base64: str,
    image_mime_type: str = "image/png",
) -> dict:
    """Validates image with Pillow and extracts visual/OCR context via Vision LLM."""
    start_time = time.perf_counter()
    try:
        raw_bytes = base64.b64decode(image_base64)
        with Image.open(io.BytesIO(raw_bytes)) as img:
            width, height = img.size
            fmt = (img.format or "PNG").lower()
            mime = image_mime_type or f"image/{fmt}"

        prompt_text = (
            f"Inspect this image carefully (resolution {width}x{height}) and extract all visual details, "
            f"visible text (OCR), numbers, charts, or UI elements relevant to the user's request:\n{query}"
        )
        resp = completion(
            model=MODELS["vision"],
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{image_base64}"}},
                    ],
                }
            ],
            temperature=0.1,
        )
        output = resp.choices[0].message.content or ""
        cost_usd = float(getattr(resp, "_hidden_params", {}).get("response_cost", 0.0) or 0.0001)
    except Exception as e:
        output = f"Vision processing error: {e}"
        cost_usd = 0.0

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    return {
        "component": MODELS["vision"],
        "output": output,
        "latency_ms": latency_ms,
        "tokens": 0,
        "cost_usd": cost_usd,
    }


def transcribe_audio(audio_base64: str, audio_filename: str = "audio.wav") -> dict:
    """Transcribes uploaded audio via Groq Whisper (LiteLLM transcription)."""
    start_time = time.perf_counter()
    try:
        audio_bytes = base64.b64decode(audio_base64)
        resp = transcription(
            model=MODELS["audio"],
            file=(audio_filename or "audio.wav", audio_bytes),
        )
        transcript = getattr(resp, "text", None) or (resp.get("text") if isinstance(resp, dict) else str(resp))
        output = (transcript or "").strip() or "No speech detected in audio."
        cost_usd = float(getattr(resp, "_hidden_params", {}).get("response_cost", 0.0) or 0.00005)
    except Exception as e:
        output = f"Audio transcription error: {e}"
        cost_usd = 0.0

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    return {
        "component": MODELS["audio"],
        "output": output,
        "latency_ms": latency_ms,
        "tokens": 0,
        "cost_usd": cost_usd,
    }
