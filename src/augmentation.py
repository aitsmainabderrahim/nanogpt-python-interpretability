"""
Data Augmentation syntaxique pour code Python via AST :
- α-renommage déterministe/aléatoire des variables locales et arguments de fonctions
  (sans toucher aux mots-clés Python, builtins ni attributs d'objets).
- Suppression aléatoire des commentaires '#'.
"""

import ast
import builtins
import keyword
import random
import re
from typing import Dict, Set

PYTHON_KEYWORDS: Set[str] = set(keyword.kwlist)
PYTHON_BUILTINS: Set[str] = set(dir(builtins))


class LocalAlphaRenamer(ast.NodeTransformer):
    """Renomme les arguments et variables locales d'une fonction en arg_i / var_i."""

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self.scope_stack: list[Dict[str, str]] = []
        self.var_counter = 0
        self.arg_counter = 0

    def _current_scope(self) -> Dict[str, str]:
        return self.scope_stack[-1] if self.scope_stack else {}

    def _is_protected(self, name: str) -> bool:
        return name in PYTHON_KEYWORDS or name in PYTHON_BUILTINS or name.startswith("__")

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        scope: Dict[str, str] = {}
        # Renommer les arguments de la fonction
        for arg in node.args.args + node.args.kwonlyargs:
            if arg.arg != "self" and arg.arg != "cls" and not self._is_protected(arg.arg):
                if arg.arg not in scope:
                    scope[arg.arg] = f"arg_{self.arg_counter}"
                    self.arg_counter += 1
                arg.arg = scope[arg.arg]

        self.scope_stack.append(scope)
        # Collecter les assignations locales
        for stmt in node.body:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    if not self._is_protected(sub.id) and sub.id not in scope:
                        scope[sub.id] = f"var_{self.var_counter}"
                        self.var_counter += 1

        node.body = [self.visit(stmt) for stmt in node.body]
        self.scope_stack.pop()
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        for scope in reversed(self.scope_stack):
            if node.id in scope:
                node.id = scope[node.id]
                break
        return node


def strip_comments_randomly(code: str, drop_prob: float = 0.7, seed: int = 42) -> str:
    """Supprime aléatoirement les commentaires '#' en fin de ligne ou sur ligne entière."""
    rng = random.Random(seed)
    out_lines = []
    for line in code.splitlines():
        if "#" in line and rng.random() < drop_prob:
            # Ne supprime que les commentaires simples hors chaînes évidentes
            stripped = re.sub(r"(?<!['\"])#.*$", "", line).rstrip()
            if stripped or line.strip().startswith("#"):
                if stripped:
                    out_lines.append(stripped)
                continue
        out_lines.append(line)
    return "\n".join(out_lines)


def augment_python_code(code: str, seed: int = 42, drop_comment_prob: float = 0.7) -> str:
    """
    Applique l'α-renommage AST + suppression aléatoire de commentaires.
    Retourne le code original si le parsing AST échoue.
    """
    try:
        tree = ast.parse(code)
        renamer = LocalAlphaRenamer(seed=seed)
        new_tree = renamer.visit(tree)
        ast.fix_missing_locations(new_tree)
        augmented = ast.unparse(new_tree)
        return strip_comments_randomly(augmented, drop_prob=drop_comment_prob, seed=seed)
    except SyntaxError:
        return code
