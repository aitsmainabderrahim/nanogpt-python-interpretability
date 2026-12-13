"""Static checks only. No generated code is executed."""
import ast
import builtins
import dis
import types
from dataclasses import dataclass

BUILTINS = set(dir(builtins)) | {"__file__", "__name__"}
COMMON_METHODS = set().union(*(dir(t) for t in (str, list, dict, tuple, set, bytes)))


def unresolved(compiled):
    """Use Python's own scope resolution, including comprehensions and closures."""
    module = {i.argval for i in dis.get_instructions(compiled) if i.opname == "STORE_NAME"}
    missing = set()
    uncertain = set()

    def visit(block):
        bound = set()
        for ins in dis.get_instructions(block):
            name = ins.argval
            if ins.opname == "STORE_NAME":
                bound.add(name)
            elif ins.opname == "DELETE_NAME":
                bound.discard(name)
            elif ins.opname == "LOAD_GLOBAL" and name not in module | BUILTINS:
                missing.add(name)
            elif ins.opname == "LOAD_NAME" and name not in bound | BUILTINS:
                if block is compiled or name not in module:
                    missing.add(name)
            elif ins.opname == "LOAD_FAST_CHECK":
                uncertain.add(name)
        for child in block.co_consts:
            if isinstance(child, types.CodeType):
                visit(child)

    visit(compiled)
    return sorted(missing), sorted(uncertain)


@dataclass
class Analysis:
    unknown: list
    risks: list
    warnings: list
    quality: int

    @property
    def rank(self):
        return (-len(self.unknown), -len(self.risks), self.quality - 3 * len(self.warnings))


class Checks(ast.NodeVisitor):
    """Conservative literal types and soft signals for unannotated inputs."""
    def __init__(self):
        self.types = {}
        self.methods = {}
        self.risks = set()
        self.warnings = set()
        self.quality = 0

    def visit_FunctionDef(self, node):
        outer = self.types, self.methods
        self.types, self.methods = {}, {}
        for arg in node.args.args + node.args.posonlyargs + node.args.kwonlyargs:
            if isinstance(arg.annotation, ast.Name) and arg.annotation.id in ("str", "dict", "list", "tuple"):
                self.types[arg.arg] = getattr(builtins, arg.annotation.id)
        for stmt in node.body:
            self.visit(stmt)
        self.types, self.methods = outer

    visit_AsyncFunctionDef = visit_FunctionDef

    def kind(self, node):
        if isinstance(node, ast.Name):
            return self.types.get(node.id)
        if isinstance(node, ast.Constant):
            return type(node.value)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            method = node.func.attr
            if method in {"startswith", "endswith", "isdigit", "isalpha"}:
                return bool
            if method in {"append", "extend", "update"}:
                return type(None)
            if method in {"split", "splitlines", "rsplit"}:
                return list
            if method in {"strip", "lower", "upper", "join"}:
                return str
        return {ast.Dict: dict, ast.List: list, ast.Tuple: tuple, ast.Set: set}.get(type(node))

    def visit_Assign(self, node):
        self.visit(node.value)
        for target in node.targets:
            self.visit(target)
            if ast.unparse(target) == ast.unparse(node.value):
                self.warnings.add("affectation à elle-même")
            if isinstance(target, ast.Name):
                if self.types.get(target.id) in (dict, list, set):
                    self.warnings.add(f"collection {target.id} réaffectée")
                self.types[target.id] = self.kind(node.value)
                self.methods.pop(target.id, None)
            elif isinstance(target, ast.Subscript):
                if self.kind(target.value) in (str, tuple):
                    self.risks.add("modification d’une séquence immuable")
                elif self.kind(target.value) is dict:
                    self.quality += 3

    def visit_If(self, node):
        self.visit(node.test)
        base = self.types.copy()
        for stmt in node.body:
            self.visit(stmt)
        left, self.types = self.types, base
        for stmt in node.orelse:
            self.visit(stmt)
        self.types = {k: v for k, v in left.items() if self.types.get(k) == v}

    def visit_Attribute(self, node):
        typ = self.kind(node.value)
        if typ and not hasattr(typ, node.attr):
            self.risks.add(f"{typ.__name__} sans attribut {node.attr}")
        if isinstance(node.value, ast.Name):
            name = node.value.id
            seen = self.methods.setdefault(name, set())
            seen.add(node.attr)
            if seen & {"startswith", "endswith", "split", "strip", "lower", "upper"} and (
                seen & {"append", "extend", "get", "pop", "items", "keys"}
            ):
                self.risks.add(f"méthodes de types différents sur {name}")
        self.generic_visit(node)

    def visit_Call(self, node):
        if isinstance(node.func, ast.Attribute) and node.func.attr in {"append", "extend", "update"}:
            if any(isinstance(arg, ast.Name) and isinstance(node.func.value, ast.Name)
                   and arg.id == node.func.value.id for arg in node.args):
                self.warnings.add("collection ajoutée à elle-même")
            if any(self.kind(arg) is type(None) for arg in node.args):
                self.warnings.add("résultat de mutation utilisé comme valeur")
        self.generic_visit(node)

    def visit_Subscript(self, node):
        base, index = self.kind(node.value), self.kind(node.slice)
        if base in (bool, int, float, type(None)):
            self.risks.add(f"indexation de {base.__name__}")
        if base in (str, list, tuple) and index in (str, list, dict, tuple):
            self.risks.add("indice de séquence incompatible")
        if isinstance(node.value, ast.Name) and isinstance(node.slice, ast.Name) and node.value.id == node.slice.id:
            self.warnings.add("collection utilisée comme son propre indice")
        self.generic_visit(node)

    def visit_BinOp(self, node):
        a, b = self.kind(node.left), self.kind(node.right)
        if isinstance(node.op, ast.Add) and a and b and (
            dict in (a, b) or (a != b and {a, b} & {str, list, tuple})
        ):
            self.risks.add("addition de types incompatibles")
        self.generic_visit(node)

    def visit_For(self, node):
        if self.kind(node.iter) in (bool, int, float, type(None)):
            self.risks.add("boucle sur une valeur non itérable")
        if isinstance(node.target, ast.Name):
            self.types[node.target.id] = str if self.kind(node.iter) is str else None
        if isinstance(node.iter, ast.Name):
            loop_names = {node.iter.id}
            if isinstance(node.target, ast.Name):
                loop_names.add(node.target.id)
            for stmt in node.body:
                for call in ast.walk(stmt):
                    if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                            and isinstance(call.func.value, ast.Name) and call.func.value.id in loop_names
                            and call.func.attr not in COMMON_METHODS):
                        self.warnings.add(f"méthode à vérifier sur un type inconnu : {ast.unparse(call.func)}")
                    if (isinstance(call, ast.Subscript) and isinstance(call.slice, ast.Name)
                            and call.slice.id == node.iter.id):
                        self.warnings.add(f"itérable {node.iter.id} utilisé comme indice ou clé")
                    if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                            and isinstance(call.func.value, ast.Name) and call.func.value.id == node.iter.id
                            and call.func.attr in {"append", "extend", "insert", "remove", "pop"}):
                        self.warnings.add(f"modification de {node.iter.id} pendant son parcours")
        self.generic_visit(node)

    def visit_Expr(self, node):
        if isinstance(node.value, (ast.Name, ast.Subscript, ast.Attribute, ast.BinOp, ast.Compare)):
            self.warnings.add("expression isolée sans effet")
        if isinstance(node.value, ast.Call) and self.kind(node.value) in (str, bool, list):
            self.warnings.add("résultat de méthode ignoré")
        self.generic_visit(node)


def analyze(code, prompt):
    tree = ast.parse(code)
    # Compilation also rejects e.g. break outside a loop, accepted by ast.parse.
    unknown, uncertain = unresolved(compile(tree, "<candidate>", "exec", dont_inherit=True))
    check = Checks()
    check.visit(tree)
    for name in uncertain:
        check.warnings.add(f"{name} potentiellement non initialisé")
    lines = [s.strip() for s in code[len(prompt):].splitlines() if s.strip() and not s.lstrip().startswith("#")]
    if not lines or all(s == "pass" for s in lines):
        check.warnings.add("complétion vide ou uniquement pass")
        check.quality -= 10
    check.quality -= 2 * (len(lines) - len(set(lines)))
    nodes = list(ast.walk(tree))
    for node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.lineno > prompt.count("\n") + 1:
            check.warnings.add("fonction imbriquée dans la complétion")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if any(isinstance(fn, ast.FunctionDef) and fn.name == node.func.id
                   and fn.lineno <= node.lineno <= fn.end_lineno for fn in nodes):
                check.warnings.add("appel récursif à vérifier")
    if any(isinstance(n, ast.Return) and n.value is not None for n in nodes):
        check.quality += 3
    for node in nodes:
        if isinstance(node, ast.Assign) and isinstance(node.value, (ast.Dict, ast.List, ast.Set)):
            for target in node.targets:
                if isinstance(target, ast.Name) and not any(
                    isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                    and n.id == target.id and n.lineno > node.lineno for n in nodes
                ):
                    check.warnings.add(f"collection {target.id} inutilisée")
    return Analysis(unknown, sorted(check.risks), sorted(check.warnings), check.quality)
