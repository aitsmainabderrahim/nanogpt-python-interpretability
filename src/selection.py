"""Select actual sampled continuations, preserving the user's prefix."""
import ast
import io
import tokenize
import warnings
from dataclasses import dataclass

from .candidate_analysis import Analysis, analyze


@dataclass
class Candidate:
    code: str
    analysis: Analysis
    stop: str
    repaired: bool

    @property
    def rank(self):
        return (*self.analysis.rank, not self.repaired)


def close_brackets(text):
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack = []
    excess = []
    try:
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type != tokenize.OP:
                continue
            if token.string in pairs:
                stack.append(pairs[token.string])
            elif token.string in pairs.values():
                if not stack:
                    excess.append(token.start)
                    continue
                if stack.pop() != token.string:
                    return text
    except (tokenize.TokenError, IndentationError):
        pass
    if excess:
        lines = text.splitlines(keepends=True)
        for row, col in reversed(excess):
            line = lines[row - 1]
            lines[row - 1] = line[:col] + line[col + 1:]
        text = "".join(lines)
    return text + "".join(reversed(stack))


def scope_end(raw, prompt):
    """Only stop at a real top-level declaration following a complete prefix."""
    offset = 0
    for line in raw.splitlines(keepends=True):
        if offset > len(prompt) and line.startswith(("def ", "async def ", "class ", "@", "# ===")):
            try:
                ast.parse(raw[:offset])
            except SyntaxError:
                pass
            else:
                return raw[:offset], "nouvelle déclaration"
        offset += len(line)
    return raw, "budget atteint"


def prepare(raw, prompt):
    if not raw.startswith(prompt):
        return None
    text, reason = scope_end(raw, prompt)
    tail = text[len(prompt):]
    # Prefer the last complete statement if the budget cut a token mid-line.
    partial = reason == "budget atteint" and not tail.endswith(("\n", "\r"))
    lines = tail.splitlines(keepends=True)
    for end in range(len(lines), 0, -1):
        suffix = "".join(lines[:end]).rstrip()
        if not any(s.strip() and not s.lstrip().startswith("#") for s in suffix.splitlines()):
            break
        code = prompt + suffix
        variants = [code]
        try:
            ast.parse(code)
        except SyntaxError:
            variants.append(close_brackets(code))
            normalized = "".join(
                " " * (round((len(s) - len(s.lstrip(" "))) / 4) * 4) + s.lstrip(" ")
                for s in suffix.splitlines(keepends=True)
            )
            variants.append(close_brackets(prompt + normalized))
        for variant in dict.fromkeys(variants):
            if not variant.startswith(prompt) or not variant[len(prompt):].strip():
                continue
            try:
                report = analyze(variant, prompt)
            except (SyntaxError, ValueError, RecursionError):
                continue
            if end > 1 and lines[end-1].rstrip() == lines[end-2].rstrip() and (
                lines[end-1].strip() in {"continue", "break", "return", "raise", "pass"}
            ):
                reason = "instruction finale répétée"
                break
            if partial and end == len(lines):
                last = suffix.splitlines()[-1].strip()
                if last.isidentifier() and last not in {"return", "break", "continue", "pass", "raise"}:
                    report.warnings.append("dernière ligne possiblement interrompue")
                    if end > 1:
                        break
            stop = reason if end == len(lines) else reason + ", fin tronquée retirée"
            return Candidate(variant, report, stop, variant != code)
    return None


def select(rows, prompt):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        candidates = [c for raw in rows if (c := prepare(raw, prompt)) is not None]
    if not candidates:
        return rows[0], (f"0/{len(rows)} candidats valides · sortie brute non validée · "
                         "variables non évaluées · budget atteint")
    best = max(candidates, key=lambda c: c.rank)
    report = best.analysis
    clean = sum(not c.analysis.unknown and not c.analysis.risks for c in candidates)
    status = (f"Syntaxe valide · {len(report.unknown)} variable(s) non définie(s)"
              + (f" ({', '.join(report.unknown)})" if report.unknown else "")
              + f" · {len(candidates)}/{len(rows)} candidats valides · "
              f"{clean} sans nom inconnu ni incompatibilité détectée · {best.stop}")
    if best.repaired:
        status += " · syntaxe réparée"
    if not clean:
        status += "\nAucun candidat sans anomalie majeure, résultat à vérifier."
    if report.risks or report.warnings:
        status += "\nAlertes statiques — " + " · ".join(report.risks + report.warnings)
    return best.code, status
