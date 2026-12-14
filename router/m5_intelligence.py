#!/usr/bin/env python3
"""Mac Studio M5 Ultra Wave 19 Intelligence Primitives for Qwen4-35B-A3B.

Reusable, zero-external-dependency (Python 3.10+ stdlib, optional `sympy`) modules used
by both `router/qwen4_m5_router.py` and `scripts/vulcan_proxy.py`:

  1. Exact `SymPy`/Python Math & STEM Expression Sanity Verifier (`verify_math_candidate`):
     - Modular residue bounds check (`mod M` / `modulo M` / `divided by M`)
     - Explicit mathematical domain sanity checks (probability in [0, 1], positive integer)
     - Safe AST / `Fraction` / optional `sympy` algebraic equation substitution check
     - Explicit inline arithmetic identity check (`A op B = C`) inside concluding steps
  2. `<think>`-Scoped `ThinkingLoopGuard`:
     - Lightweight word/char n-gram & repeated-line detector operating STRICTLY inside
       `<think>...</think>` spans or `reasoning_content` fields (never touches normal answers)
     - Supports both incremental streaming deltas and batch completion audits
  3. Zero-Truncation Graceful Thinking-Budget Forcing (`answer_room=4096`):
     - Passes Splash-native `thinking_token_budget` reserving `answer_room` output tokens
     - Applies Qwen4's official early-stop continuation (`QWEN4_EARLY_STOP_CONTINUATION`)
       on near-cap / truncated-thought rollouts or terminated thinking loops
  4. Strict JSON Tool Schema 400 fallback (`relax_strict_tools`)
"""
from __future__ import annotations

import ast
import json
import math
import operator
import re
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable

try:
    import sympy as _sympy  # type: ignore[import-not-found]
except Exception:
    _sympy = None

# Official Qwen4 early-stop thinking continuation forcing crisp final answer emission.
QWEN4_EARLY_STOP_CONTINUATION = (
    "\n\nConsidering the limited time by the user, I have to give the solution "
    "based on the thinking directly now.\n</think>\n\n"
)

DEFAULT_ANSWER_ROOM = 4096


# ============================================================================
# 1. Exact SymPy / Python Stdlib Math & STEM Expression Sanity Verifier
# ============================================================================

@dataclass
class MathVerifyResult:
    ran: bool
    passed: int
    total: int
    issues: list[str]
    engine: str = "stdlib"


_SAFE_BINOPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARYOPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "ln": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "gcd": math.gcd,
    "comb": math.comb,
    "factorial": math.factorial,
}
_SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def _normalize_math_expr(expr: str) -> str:
    """Convert light LaTeX/text math syntax into valid Python expression syntax."""
    s = (expr or "").strip().strip("$").strip()
    if not s:
        return ""
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("×", "*").replace("·", "*")
    s = s.replace("−", "-").replace("–", "-").replace("÷", "/")
    s = re.sub(r"\\left|\\right", "", s)
    # Replace \frac{a}{b} (non-nested)
    for _ in range(4):
        s_new = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        if s_new == s:
            break
        s = s_new
    # Replace \sqrt{a}
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    # Replace \pi, \sin, \cos, \tan, \ln, \log
    s = re.sub(r"\\(pi|sin|cos|tan|ln|log|exp)\b", r"\1", s)
    # Power caret `^` -> `**`
    s = s.replace("^", "**")
    # Remove thousands commas inside numbers like `1,000`
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    # Implicit multiplication: `3x` -> `3*x`, `2(x+1)` -> `2*(x+1)`, `)x` -> `)*x`, `)(` -> `)*(`
    s = re.sub(r"(\d)\s*([a-zA-Z(])", r"\1*\2", s)
    s = re.sub(r"(\))\s*([a-zA-Z0-9(])", r"\1*\2", s)
    return s.strip()


def _eval_ast_exact(node: ast.AST, env: dict[str, Fraction | float], use_fraction: bool) -> Fraction | float:
    if isinstance(node, ast.Expression):
        return _eval_ast_exact(node.body, env, use_fraction)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            raise ValueError("bool not allowed")
        if isinstance(node.value, int):
            return Fraction(node.value) if use_fraction else float(node.value)
        if isinstance(node.value, float):
            return Fraction(str(node.value)) if use_fraction else node.value
        raise ValueError("non-numeric constant")
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if not use_fraction and node.id in _SAFE_CONSTS:
            return _SAFE_CONSTS[node.id]
        raise ValueError(f"unknown symbol {node.id}")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
        return _SAFE_UNARYOPS[type(node.op)](_eval_ast_exact(node.operand, env, use_fraction))
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        left = _eval_ast_exact(node.left, env, use_fraction)
        right = _eval_ast_exact(node.right, env, use_fraction)
        if isinstance(node.op, ast.Pow):
            exp_f = float(right)
            if abs(exp_f) > 500:
                raise ValueError("exponent too large")
            if use_fraction and isinstance(right, Fraction) and right.denominator != 1:
                raise ValueError("fractional exponent requires float")
            if use_fraction and isinstance(right, Fraction):
                return left ** int(right)
            return float(left) ** exp_f
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError("division by zero")
        return _SAFE_BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        if node.keywords or len(node.args) > 2:
            raise ValueError("unsupported call")
        fn = _SAFE_FUNCS[node.func.id]
        args = [_eval_ast_exact(a, env, use_fraction) for a in node.args]
        if node.func.id == "factorial":
            n_val = int(args[0])
            if n_val < 0 or n_val > 200 or float(args[0]) != n_val:
                raise ValueError("factorial domain")
            res = fn(n_val)
            return Fraction(res) if use_fraction else float(res)
        if node.func.id in ("gcd", "comb"):
            ia = [int(a) for a in args]
            if any(float(a) != iv for a, iv in zip(args, ia)):
                raise ValueError("int args required")
            if node.func.id == "comb" and max(ia) > 200:
                raise ValueError("comb domain")
            res = fn(*ia)
            return Fraction(res) if use_fraction else float(res)
        if use_fraction and node.func.id != "abs":
            raise ValueError("transcendental requires float")
        res = fn(*[float(a) if not use_fraction else a for a in args])
        return res
    raise ValueError(f"unsupported ast node {type(node).__name__}")


def _safe_eval_number(expr: str, env: dict[str, Fraction] | None = None) -> tuple[Fraction | float | None, str]:
    """Safely evaluate a math expression using optional SymPy or exact Fraction/float AST."""
    norm = _normalize_math_expr(expr)
    if not norm or len(norm) > 160:
        return None, "stdlib"
    if _sympy is not None:
        try:
            subs = {k: _sympy.Rational(v.numerator, v.denominator) for k, v in (env or {}).items()}
            sym_expr = _sympy.sympify(norm, locals={**_SAFE_FUNCS, **_SAFE_CONSTS})
            val = sym_expr.subs(subs)
            if val.is_number and val.is_real is not False:
                if val.is_Rational:
                    return Fraction(int(val.p), int(val.q)), "sympy"
                fval = float(val.evalf())
                if math.isfinite(fval):
                    return fval, "sympy"
        except Exception:
            pass

    try:
        tree = ast.parse(norm, mode="eval")
    except SyntaxError:
        return None, "stdlib"
    try:
        val_frac = _eval_ast_exact(tree, dict(env or {}), use_fraction=True)
        return val_frac, "stdlib"
    except Exception:
        pass
    try:
        f_env = {k: float(v) for k, v in (env or {}).items()}
        val_flt = _eval_ast_exact(tree, f_env, use_fraction=False)
        if isinstance(val_flt, (int, float)) and math.isfinite(val_flt):
            return float(val_flt), "stdlib"
    except Exception:
        pass
    return None, "stdlib"


def _extract_final_numeric_str(response_text: str) -> str | None:
    s = (response_text or "").strip()
    if not s:
        return None
    boxed = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", s)
    if boxed:
        cand = boxed[-1].strip().strip("$")
        m_wrap = re.fullmatch(r"\\(?:text|textbf|mathrm|mathbf)\{([^{}]+)\}", cand)
        if m_wrap:
            cand = m_wrap.group(1).strip()
        if cand:
            return cand
    m_ans = re.search(
        r"(?:^|\n)\s*\*{0,2}(?:final\s+)?answer\*{0,2}\s*[:\-]\s*\*{0,2}\s*\$?([^\n$]+?)\$?\*{0,2}\.?\s*$",
        s,
        re.IGNORECASE,
    )
    if m_ans:
        return m_ans.group(1).strip()
    return None


def _values_equal(a: Fraction | float, b: Fraction | float, rel_tol: float = 1e-6, abs_tol: float = 1e-7) -> bool:
    if isinstance(a, Fraction) and isinstance(b, Fraction):
        return a == b
    return math.isclose(float(a), float(b), rel_tol=rel_tol, abs_tol=abs_tol)


def verify_math_candidate(user_prompt: str, response_text: str) -> MathVerifyResult:
    """General algebraic / numeric / modular / domain sanity verifier (stdlib + optional SymPy).

    Zero benchmark hardcoding: checks only explicit mathematical invariants directly present
    in `user_prompt` and `response_text`:
      1. Explicit modulo residue bounds (`remainder ... divided by M` / `modulo M`).
      2. Explicit domain invariants (probability in [0, 1], positive integer).
      3. Single-variable equation substitution when prompt explicitly asks to solve an equation.
      4. Explicit pure-arithmetic `LHS = RHS` checks in the candidate's concluding derivation.
    """
    issues: list[str] = []
    checks_total = 0
    checks_passed = 0
    engine = "sympy" if _sympy is not None else "stdlib"

    p_txt = user_prompt or ""
    r_txt = response_text or ""
    # Skip code-heavy responses (handled by Python execution verifier)
    if "```python" in r_txt.lower() or re.search(r"^\s*def\s+\w+\s*\(", r_txt, re.M):
        return MathVerifyResult(False, 0, 0, [], engine=engine)

    final_raw = _extract_final_numeric_str(r_txt)
    final_val: Fraction | float | None = None
    if final_raw:
        # Handle `x = 5` inside \boxed{x = 5}
        m_var_ans = re.fullmatch(r"[a-zA-Z]\s*=\s*(.+)", final_raw)
        eval_str = m_var_ans.group(1).strip() if m_var_ans else final_raw
        if not re.fullmatch(r"\(?[A-Ja-j]\)?\.?", eval_str):
            final_val, eng = _safe_eval_number(eval_str)
            if eng == "sympy":
                engine = "sympy"

    # 1. Explicit modular residue bounds check
    if final_val is not None:
        m_mod = re.search(
            r"(?:remainder\s+(?:when|after)[^.\n]{0,120}?\bdivided\s+by\s+|(?:answer\s+)?(?:mod|modulo)\s+)(\d[\d,]*|10\s*\^\s*9\s*\+\s*7)\b",
            p_txt,
            re.IGNORECASE,
        )
        if m_mod:
            raw_m = m_mod.group(1).replace(",", "").replace(" ", "")
            mod_val = 1000000007 if raw_m == "10^9+7" else int(raw_m)
            if mod_val >= 2:
                checks_total += 1
                is_int = isinstance(final_val, Fraction) and final_val.denominator == 1
                if not is_int:
                    issues.append(f"Prompt asks for residue modulo {mod_val}, but final answer {final_raw!r} is not an integer.")
                else:
                    iv = int(final_val)
                    if iv < 0 or iv >= mod_val:
                        issues.append(
                            f"Final answer {iv} violates canonical modulo-{mod_val} residue range [0, {mod_val - 1}]."
                        )
                    else:
                        checks_passed += 1

    # 2. Explicit probability domain [0, 1] check (skip percentage questions)
    if final_val is not None and re.search(r"\b(?:find|compute|what\s+is)\s+the\s+probability\b", p_txt, re.IGNORECASE):
        if not re.search(r"\b(?:percent|percentage|%)\b", p_txt, re.IGNORECASE) and "%" not in (final_raw or ""):
            checks_total += 1
            fv = float(final_val)
            if fv < -1e-9 or fv > 1.0 + 1e-9:
                issues.append(f"Prompt asks for a probability in [0, 1], but final answer evaluates to {fv:.6g}.")
            else:
                checks_passed += 1

    # 3. Single-variable algebraic equation substitution check (`solve for x: <lhs> = <rhs>`)
    if final_val is not None:
        eq_pat = re.compile(
            r"(?:solve(?:\s+for\s+([a-zA-Z]))?[^:\n]{0,40}[:\s]+|equation\s+)([0-9a-zA-Z\s+\-*/^().\\{}]+?)\s*=\s*([0-9a-zA-Z\s+\-*/^().\\{}]+?)(?:[.,;?\n]|$)",
            re.IGNORECASE,
        )
        m_eq = eq_pat.search(p_txt)
        if m_eq:
            var_hint = m_eq.group(1)
            lhs_raw = m_eq.group(2).strip()
            rhs_raw = m_eq.group(3).strip()
            lhs_norm = _normalize_math_expr(lhs_raw)
            rhs_norm = _normalize_math_expr(rhs_raw)
            syms = sorted(
                {
                    tok
                    for tok in re.findall(r"\b[a-zA-Z]+\b", f"{lhs_norm} {rhs_norm}")
                    if tok not in _SAFE_FUNCS and tok not in _SAFE_CONSTS
                }
            )
            target_var = var_hint if (var_hint and var_hint in syms) else (syms[0] if len(syms) == 1 else None)
            if target_var and len(syms) == 1 and isinstance(final_val, (Fraction, float)):
                sub_val = final_val if isinstance(final_val, Fraction) else Fraction(str(final_val))
                lv, eng_l = _safe_eval_number(lhs_norm, {target_var: sub_val})
                rv, eng_r = _safe_eval_number(rhs_norm, {target_var: sub_val})
                if eng_l == "sympy" or eng_r == "sympy":
                    engine = "sympy"
                if lv is not None and rv is not None:
                    checks_total += 1
                    if _values_equal(lv, rv):
                        checks_passed += 1
                    else:
                        issues.append(
                            f"Equation substitution failed: plugging {target_var}={final_raw} into "
                            f"'{lhs_raw} = {rhs_raw}' gives LHS={float(lv):.6g} != RHS={float(rv):.6g}."
                        )

    # 4. Explicit pure-arithmetic `LHS = RHS` identity audit in response text
    #    Matches clean numeric calculations like `17 * 23 = 381` or `2^10 - 1 = 1025` (ignores approximations `≈`/`~`)
    arith_re = re.compile(
        r"(?<![A-Za-z0-9_~≈])([0-9][0-9\s+\-*/^().,]*[+\-*/^][0-9\s+\-*/^().,]*)\s*=\s*(-?\d+(?:\.\d+)?(?:/\d+)?)(?![A-Za-z0-9_%]|\.\d)"
    )
    checked_pairs = 0
    for m_ar in arith_re.finditer(r_txt[-4000:]):
        if checked_pairs >= 6:
            break
        lhs_s = m_ar.group(1).strip()
        rhs_s = m_ar.group(2).strip()
        # Skip trivial date/range patterns or mismatched parens
        if lhs_s.count("(") != lhs_s.count(")"):
            continue
        # Require at least one operator with digits on both sides
        if not re.search(r"\d\s*[+\-*/^]\s*\(?\d", lhs_s):
            continue
        # Skip rounding/approximate context right before or after
        span_lo = max(0, m_ar.start() - 24)
        span_hi = min(len(r_txt[-4000:]), m_ar.end() + 24)
        ctx = r_txt[-4000:][span_lo:span_hi].lower()
        if any(w in ctx for w in ("approx", "≈", "round", "mod", "≡", "~", "roughly", "about")):
            continue
        lv, _ = _safe_eval_number(lhs_s)
        rv, _ = _safe_eval_number(rhs_s)
        if lv is None or rv is None:
            continue
        checked_pairs += 1
        checks_total += 1
        # Allow minor decimal truncation if RHS has decimal point (e.g., 1/3 = 0.333)
        if "." in rhs_s:
            dec_places = len(rhs_s.split(".", 1)[1])
            tol = max(1e-6, 0.51 * (10.0 ** (-dec_places)))
            ok = abs(float(lv) - float(rv)) <= tol
        else:
            ok = _values_equal(lv, rv)
        if ok:
            checks_passed += 1
        else:
            expected_str = str(lv) if isinstance(lv, Fraction) and lv.denominator == 1 else f"{float(lv):.6g}"
            issues.append(f"Arithmetic slip in derivation: '{lhs_s}' evaluates to {expected_str}, not {rhs_s}.")

    return MathVerifyResult(
        ran=(checks_total > 0),
        passed=checks_passed,
        total=checks_total,
        issues=issues,
        engine=engine,
    )


def is_math_verify_requested(
    payload: dict[str, Any],
    headers: Any = None,
    *,
    default_enabled: bool = False,
) -> bool:
    """Check explicit opt-in body field or HTTP header for SymPy/Python math sanity verification."""
    body_val = payload.get("math_verify")
    if isinstance(body_val, bool):
        return body_val
    if isinstance(body_val, str):
        low = body_val.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    if headers is not None:
        hval = headers.get("X-Qwen4-Math-Verify") or headers.get("x-qwen4-math-verify")
        if hval is not None:
            low = str(hval).strip().lower()
            if low in ("1", "true", "yes", "on"):
                return True
            if low in ("0", "false", "no", "off"):
                return False
    return bool(default_enabled)


# ============================================================================
# 2. <think>-Scoped ThinkingLoopGuard (Streaming + Batch)
# ============================================================================

@dataclass
class LoopGuardAction:
    triggered: bool = False
    reason: str = ""
    repeated_snippet: str = ""
    clean_think_prefix: str = ""


@dataclass
class LoopGuardResult:
    triggered: bool
    reason: str
    repeated_snippet: str
    clean_think_prefix: str
    think_chars_scanned: int


class ThinkingLoopGuard:
    """Lightweight n-gram + line repetition detector STRICTLY scoped to `<think>...</think>` / `reasoning_content`.

    NEVER triggers on normal final answers, code tables, or repeated output outside `<think>`.
    """

    def __init__(
        self,
        *,
        ngram_words: int = 12,
        repeat_threshold: int = 3,
        min_think_chars: int = 240,
        min_line_chars: int = 36,
    ):
        self.ngram_words = max(4, int(ngram_words))
        self.repeat_threshold = max(2, int(repeat_threshold))
        self.min_think_chars = max(64, int(min_think_chars))
        self.min_line_chars = max(16, int(min_line_chars))
        self.reset()

    def reset(self) -> None:
        self._in_think_tag = False
        self._tag_tail = ""
        self._think_buf: list[str] = []
        self._think_chars = 0
        self._triggered = False
        self._reason = ""
        self._snippet = ""
        self._clean_prefix = ""

    @property
    def think_text(self) -> str:
        return "".join(self._think_buf)

    def _extract_think_delta_from_content(self, delta: str) -> str:
        """Incrementally extract ONLY bytes strictly inside `<think>...</think>` across chunk boundaries."""
        if not delta:
            return ""
        text = self._tag_tail + delta
        self._tag_tail = ""
        out: list[str] = []
        pos = 0
        while pos < len(text):
            if not self._in_think_tag:
                idx = text.find("<think>", pos)
                if idx == -1:
                    # Keep at most 6 trailing chars in case `<think>` is split across chunks
                    keep = min(6, len(text) - pos)
                    self._tag_tail = text[len(text) - keep :]
                    break
                self._in_think_tag = True
                pos = idx + 7
            else:
                idx = text.find("</think>", pos)
                if idx == -1:
                    # Emit everything except potential partial `</think>` suffix (up to 7 chars)
                    safe_end = max(pos, len(text) - 7)
                    if safe_end > pos:
                        out.append(text[pos:safe_end])
                    self._tag_tail = text[safe_end:]
                    break
                out.append(text[pos:idx])
                self._in_think_tag = False
                pos = idx + 8
        return "".join(out)

    def _scan_think_buffer(self, full_think: str) -> LoopGuardAction:
        if len(full_think) < self.min_think_chars:
            return LoopGuardAction(triggered=False)

        # 1. Repeated substantial line check (fast & catches cyclical reasoning lines)
        line_counts: Counter[str] = Counter()
        first_seen_pos: dict[str, int] = {}
        offset = 0
        for raw_ln in full_think.splitlines(keepends=True):
            norm_ln = re.sub(r"\s+", " ", raw_ln).strip().lower()
            if len(norm_ln) >= self.min_line_chars:
                if norm_ln not in first_seen_pos:
                    first_seen_pos[norm_ln] = offset + len(raw_ln)
                line_counts[norm_ln] += 1
                if line_counts[norm_ln] >= self.repeat_threshold:
                    cut = first_seen_pos[norm_ln]
                    return LoopGuardAction(
                        triggered=True,
                        reason=f"repeated_think_line({line_counts[norm_ln]}x)",
                        repeated_snippet=norm_ln[:120],
                        clean_think_prefix=full_think[:cut].strip(),
                    )
            offset += len(raw_ln)

        # 2. Sliding word n-gram repetition check (catches paragraph/sentence runaway loops)
        tokens: list[tuple[str, int, int]] = [
            (m.group(0).lower(), m.start(), m.end()) for m in re.finditer(r"[A-Za-z0-9_']+|[.,;:!?=+-]", full_think)
        ]
        n = self.ngram_words
        if len(tokens) >= n * self.repeat_threshold:
            ng_counts: Counter[tuple[str, ...]] = Counter()
            ng_first_end: dict[tuple[str, ...], int] = {}
            ng_last_idx: dict[tuple[str, ...], int] = {}
            words = [t[0] for t in tokens]
            for i in range(0, len(words) - n + 1):
                gram = tuple(words[i : i + n])
                # Avoid counting overlapping shifts of the exact same occurrence
                prev_i = ng_last_idx.get(gram, -n - 1)
                if i - prev_i < n:
                    continue
                ng_last_idx[gram] = i
                if gram not in ng_first_end:
                    ng_first_end[gram] = tokens[i + n - 1][2]
                ng_counts[gram] += 1
                if ng_counts[gram] >= self.repeat_threshold:
                    cut = ng_first_end[gram]
                    return LoopGuardAction(
                        triggered=True,
                        reason=f"repeated_think_ngram({n}w,{ng_counts[gram]}x)",
                        repeated_snippet=" ".join(gram)[:120],
                        clean_think_prefix=full_think[:cut].strip(),
                    )
        return LoopGuardAction(triggered=False)

    def feed(self, *, reasoning_delta: str = "", content_delta: str = "") -> LoopGuardAction:
        """Feed one streaming delta. Inspects ONLY `reasoning_delta` and `<think>...</think>` inside `content_delta`."""
        if self._triggered:
            return LoopGuardAction(
                triggered=True,
                reason=self._reason,
                repeated_snippet=self._snippet,
                clean_think_prefix=self._clean_prefix,
            )
        piece = ""
        if reasoning_delta:
            piece += reasoning_delta
        if content_delta:
            piece += self._extract_think_delta_from_content(content_delta)
        if not piece:
            return LoopGuardAction(triggered=False)

        self._think_buf.append(piece)
        self._think_chars += len(piece)
        if self._think_chars < self.min_think_chars:
            return LoopGuardAction(triggered=False)

        action = self._scan_think_buffer("".join(self._think_buf))
        if action.triggered:
            self._triggered = True
            self._reason = action.reason
            self._snippet = action.repeated_snippet
            self._clean_prefix = action.clean_think_prefix
        return action

    def check_text(self, *, reasoning_text: str = "", content_text: str = "") -> LoopGuardResult:
        """Batch check on a completed response's thinking portion ONLY (ignores final answer outside `<think>`)."""
        self.reset()
        think_parts: list[str] = []
        if reasoning_text:
            think_parts.append(reasoning_text)
        if content_text and "<think>" in content_text:
            pos = 0
            while True:
                s = content_text.find("<think>", pos)
                if s == -1:
                    break
                e = content_text.find("</think>", s + 7)
                if e == -1:
                    think_parts.append(content_text[s + 7 :])
                    break
                think_parts.append(content_text[s + 7 : e])
                pos = e + 8
        full_think = "\n".join(p for p in think_parts if p)
        if not full_think:
            return LoopGuardResult(False, "", "", "", 0)
        act = self._scan_think_buffer(full_think)
        return LoopGuardResult(
            triggered=act.triggered,
            reason=act.reason,
            repeated_snippet=act.repeated_snippet,
            clean_think_prefix=act.clean_think_prefix,
            think_chars_scanned=len(full_think),
        )


# ============================================================================
# 3. Zero-Truncation Graceful Thinking-Budget Forcing (`answer_room=4096`)
# ============================================================================

def apply_thinking_budget(
    body: dict[str, Any],
    *,
    answer_room: int = DEFAULT_ANSWER_ROOM,
    force_budget_from_max_tokens: bool = False,
) -> dict[str, Any]:
    """Ensure Splash-native `thinking_token_budget` is populated cleanly with answer room.

    - Translates any `reasoning_budget_tokens` to Splash's `thinking_token_budget`.
    - When `force_budget_from_max_tokens=True` and `answer_room > 0`, caps `thinking_token_budget`
      at `max(512, max_tokens - answer_room)` whenever `max_tokens > answer_room + 512` and
      thinking is not explicitly disabled (`enable_thinking=False` / `reasoning_effort=none` / `-1`).
    """
    out = dict(body)
    ctk = out.get("chat_template_kwargs") if isinstance(out.get("chat_template_kwargs"), dict) else {}
    re_eff = str(out.get("reasoning_effort") or ctk.get("reasoning_effort") or "").strip().lower()
    thinking_disabled = (
        ctk.get("enable_thinking") is False
        or out.get("enable_thinking") is False
        or re_eff in ("none", "off")
    )
    if thinking_disabled:
        return out

    if "reasoning_budget_tokens" in out and "thinking_token_budget" not in out:
        try:
            rbt = int(out["reasoning_budget_tokens"])
            if rbt >= 0:
                out["thinking_token_budget"] = rbt
        except (TypeError, ValueError):
            pass

    if force_budget_from_max_tokens and answer_room > 0 and "thinking_token_budget" not in out:
        raw_max = out.get("max_tokens")
        if isinstance(raw_max, int) and not isinstance(raw_max, bool) and raw_max > answer_room + 512:
            out["thinking_token_budget"] = max(512, raw_max - answer_room)

    return out


def is_truncated_thinking(resp_obj: dict[str, Any]) -> tuple[bool, str]:
    """Return `(truncated, partial_think_text)` if completion ran out of tokens mid-thought."""
    choice = (resp_obj.get("choices") or [{}])[0]
    finish = str(choice.get("finish_reason") or "")
    msg = choice.get("message") or {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")

    # Unclosed <think> tag inside content
    if "<think>" in content and "</think>" not in content:
        idx = content.rfind("<think>")
        partial = content[idx + 7 :].strip()
        return True, partial

    # Hit length limit while still inside reasoning_content (empty final content & no tool calls)
    if finish == "length" and not content.strip() and not (msg.get("tool_calls") or []) and reasoning.strip():
        return True, reasoning.strip()

    return False, ""


def build_early_stop_continuation_body(
    orig_payload: dict[str, Any],
    partial_think: str,
    *,
    answer_room: int = DEFAULT_ANSWER_ROOM,
    model_override: str | None = None,
) -> dict[str, Any]:
    """Build a KV-hot non-thinking continuation using Qwen4's official early-stop text."""
    body = dict(orig_payload)
    for k in ("loop_depth", "loop_verify", "best_of_n", "compact_context", "verify_before_exit", "math_verify", "searchevo_harness"):
        body.pop(k, None)
    if model_override:
        body["model"] = model_override
    body["stream"] = False

    trimmed_think = (partial_think or "").strip()
    if len(trimmed_think) > 12000:
        trimmed_think = trimmed_think[:6000] + "\n...[condensed]...\n" + trimmed_think[-5000:]

    msgs = list(orig_payload.get("messages") or [])
    msgs.append({
        "role": "assistant",
        "content": f"<think>\n{trimmed_think}{QWEN4_EARLY_STOP_CONTINUATION}",
    })
    msgs.append({
        "role": "user",
        "content": (
            "Provide ONLY the complete, clean final answer directly fulfilling my original request "
            "based on your analysis above."
        ),
    })
    body["messages"] = msgs
    body["temperature"] = 0.0
    body["max_tokens"] = max(512, int(answer_room))
    body["thinking_token_budget"] = 0
    body["reasoning_effort"] = "none"
    orig_ctk = dict(orig_payload.get("chat_template_kwargs") or {})
    body["chat_template_kwargs"] = {**orig_ctk, "enable_thinking": False}
    return body


def recover_truncated_thinking(
    post_json_fn: Callable[[str, dict[str, Any]], tuple[int, bytes, dict[str, str]]],
    backend_url: str,
    orig_payload: dict[str, Any],
    resp_obj: dict[str, Any],
    *,
    answer_room: int = DEFAULT_ANSWER_ROOM,
    model_override: str | None = None,
    loop_guard: ThinkingLoopGuard | None = None,
) -> tuple[dict[str, Any], bool, str]:
    """Recover mid-thought truncation or `<think>` repetition loop via official Qwen4 early-stop continuation.

    Returns `(final_resp_obj, did_recover, reason)`.
    """
    choice = (resp_obj.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")

    trunc, partial = is_truncated_thinking(resp_obj)
    reason = "truncated_thinking" if trunc else ""

    if not trunc and loop_guard is not None:
        lg = loop_guard.check_text(reasoning_text=reasoning, content_text=content)
        if lg.triggered and (not content.strip() or "<think>" in content or str(choice.get("finish_reason") or "") == "length"):
            trunc = True
            partial = lg.clean_think_prefix or reasoning[:4000]
            reason = f"loop_guard:{lg.reason}"

    if not trunc:
        return resp_obj, False, ""

    cont_body = build_early_stop_continuation_body(
        orig_payload,
        partial,
        answer_room=answer_room,
        model_override=model_override,
    )
    try:
        st, raw, _ = post_json_fn(f"{backend_url.rstrip('/')}/v1/chat/completions", cont_body)
    except Exception:
        return resp_obj, False, ""
    if st != 200:
        return resp_obj, False, ""
    try:
        cont_obj = json.loads(raw.decode("utf-8", "replace"))
    except Exception:
        return resp_obj, False, ""
    if not isinstance(cont_obj, dict):
        return resp_obj, False, ""
    c_msg = ((cont_obj.get("choices") or [{}])[0]).get("message") or {}
    c_txt = str(c_msg.get("content") or "").strip()
    if not c_txt:
        return resp_obj, False, ""

    merged = dict(cont_obj)
    u1 = resp_obj.get("usage") or {}
    u2 = cont_obj.get("usage") or {}
    if u1 or u2:
        c1 = int(u1.get("completion_tokens", 0))
        c2 = int(u2.get("completion_tokens", 0))
        pt = int(u1.get("prompt_tokens", u2.get("prompt_tokens", 0)))
        merged["usage"] = {
            "prompt_tokens": pt,
            "completion_tokens": c1 + c2,
            "total_tokens": pt + c1 + c2,
            "recovery_completion_tokens": c2,
        }
    merged["qwen4_truncation_recovery"] = {
        "recovered": True,
        "reason": reason,
        "answer_room": answer_room,
    }
    return merged, True, reason


# ============================================================================
# 4. Strict JSON Tool Schema 400 Fallback
# ============================================================================

def relax_strict_tools(body: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Return a copy with tools[*].function.strict=False when a strict JSON schema is unsatisfiable."""
    tools = body.get("tools")
    if not isinstance(tools, list):
        return body, False
    changed = False
    new_tools = []
    for t in tools:
        if isinstance(t, dict):
            t2 = dict(t)
            fn = t2.get("function")
            if isinstance(fn, dict) and fn.get("strict") is True:
                fn2 = dict(fn)
                fn2["strict"] = False
                t2["function"] = fn2
                changed = True
            if t2.get("strict") is True:
                t2["strict"] = False
                changed = True
            new_tools.append(t2)
        else:
            new_tools.append(t)
    if not changed:
        return body, False
    out = dict(body)
    out["tools"] = new_tools
    return out, True
