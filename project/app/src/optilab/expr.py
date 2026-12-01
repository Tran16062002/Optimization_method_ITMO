"""Безопасный разбор формул, введённых пользователем: "f(x) = x + sin(3.14159*x)",
"x^2 + 2*y^2", "x**2 + y**2 = 5".

Строка разбирается модулем ast, и разрешены только числа, переменные, арифметика и
функции из белого списка. Поэтому eval() произвольного кода невозможен.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass

import numpy as np

FUNCS = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "tg": np.tan,
    "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan, "arctg": np.arctan,
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    "exp": np.exp, "log": np.log, "ln": np.log, "log10": np.log10, "log2": np.log2,
    "sqrt": np.sqrt, "abs": np.abs, "sign": np.sign, "floor": np.floor, "ceil": np.ceil,
    "min": np.minimum, "max": np.maximum,
}
CONSTS = {"pi": np.pi, "e": np.e}
_ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Load,
            ast.Call, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd,
            ast.Mod)
_PREFERRED = ["x", "y", "z", "w", "t", "u", "v"]
_PREFIX = re.compile(r"^\s*[A-Za-z_]\w*\s*\(([^)]*)\)\s*=(?!=)")


class ExprError(ValueError):
    pass


@dataclass
class Expr:
    text: str          # нормализованный текст (Python-синтаксис)
    variables: list[str]
    code: object

    def __call__(self, *args):
        ns = dict(FUNCS)
        ns.update(CONSTS)
        ns.update(zip(self.variables, args))
        return eval(self.code, {"__builtins__": {}}, ns)  # код проверен в _check

    def vec(self, x):
        """Вызов от вектора x = (x1, ..., xn)."""
        return float(self(*np.asarray(x, dtype=float)))

    def to_sympy(self):
        import sympy as sp
        loc = {v: sp.Symbol(v, real=True) for v in self.variables}
        loc.update({"pi": sp.pi, "e": sp.E, "ln": sp.log, "tg": sp.tan, "arctg": sp.atan,
                    "abs": sp.Abs, "sign": sp.sign, "min": sp.Min, "max": sp.Max})
        return sp.sympify(self.text, locals=loc), [loc[v] for v in self.variables]


def _normalize(s: str) -> tuple[str, list[str] | None]:
    s = s.strip().replace("^", "**").replace("−", "-").replace("·", "*").replace("×", "*")
    declared = None
    m = _PREFIX.match(s)
    if m:
        declared = [v.strip() for v in m.group(1).split(",") if v.strip()]
        s = s[m.end():]
    return s.strip(), declared


def _check(tree: ast.AST) -> set[str]:
    names = set()
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise ExprError(f"Недопустимая конструкция: {type(node).__name__}")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            raise ExprError("Допускаются только числовые константы")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in FUNCS:
                raise ExprError("Неизвестная функция")
            if node.keywords:
                raise ExprError("Именованные аргументы не поддерживаются")
        if isinstance(node, ast.Name):
            names.add(node.id)
    funcs = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call)}
    return names - funcs - set(CONSTS)


def order_vars(names, declared=None) -> list[str]:
    if declared:
        return list(declared)
    pref = [v for v in _PREFERRED if v in names]
    return pref + sorted(set(names) - set(pref))


def parse(s: str, variables: list[str] | None = None) -> Expr:
    text, declared = _normalize(s)
    if not text:
        raise ExprError("Пустое выражение")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ExprError(f"Синтаксическая ошибка: {exc.msg}") from None
    names = _check(tree)
    vars_ = variables or order_vars(names, declared)
    unknown = names - set(vars_)
    if unknown:
        raise ExprError(f"Неизвестные имена: {', '.join(sorted(unknown))}")
    return Expr(text=text, variables=vars_, code=compile(tree, "<expr>", "eval"))


def parse_equation(s: str, variables: list[str] | None = None) -> Expr:
    """'x^2 + y^2 = 5' -> выражение g = (x^2 + y^2) - (5), ограничение g = 0."""
    s = s.replace("==", "=")
    if s.count("=") > 1:
        raise ExprError("В ограничении должен быть один знак '='")
    if "=" in s:
        lhs, rhs = s.split("=")
        s = f"({lhs}) - ({rhs})"
    return parse(s, variables)


def variables_of(*exprs: str) -> list[str]:
    names: set[str] = set()
    declared = None
    for i, s in enumerate(exprs):
        s = s.replace("==", "=")
        text, decl = _normalize(s)
        if i == 0 and decl:
            declared = decl
        for part in text.split("="):
            if part.strip():
                try:
                    names |= _check(ast.parse(part.strip(), mode="eval"))
                except SyntaxError as exc:
                    raise ExprError(f"Синтаксическая ошибка: {exc.msg}") from None
    return order_vars(names, declared)
