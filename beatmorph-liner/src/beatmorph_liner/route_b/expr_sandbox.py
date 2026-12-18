"""Route B v3 安全 AST 数学公式沙盒（`ParametricExprSpec` 解析与向量化求值）。

设计红线：
1. 绝对禁止 `eval` / `exec` / `compile`；基于 Python `ast` 严格白名单递归求值。
2. 仅允许纯数学变量（`k, N, idx_norm, u, beat, energy, pi`）与 13 个受限纯函数
   （`sin, cos, tan, abs, min, max, pow, sqrt, exp, clamp, lerp, smoothstep, sign`）。
3. 显式拒绝属性访问（`Attribute`）、导入（`Import`）、下标（`Subscript`）、Lambda、
   推导式、控制流、超长表达式、超额节点数与超大字面幂指数。
4. 当 `channel == VisualChannel.EXTENDED` 时强制将所有输出坐标投影进声明的
   `PeripheralZone`（严禁侵入屏幕中央落键神圣区），并钳位有限长 `scaleX / scaleY` 与 `alpha`。
"""

from __future__ import annotations

import ast
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from beatmorph.core.contracts import (
    RPE_ALPHA_MAX,
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
)
from beatmorph_liner.route_b.scene_ir import (
    EXTENDED_MAX_ALPHA,
    PARAMETRIC_MAX_EXPR_LEN,
    PERIPHERAL_INNER_X_PX,
    PERIPHERAL_OUTER_X_PX,
    PERIPHERAL_SKY_Y_MAX_PX,
    PERIPHERAL_SKY_Y_MIN_PX,
    ParametricExprSpec,
    PeripheralZone,
    VisualChannel,
)

#: 白名单变量集合
ALLOWED_VARS: Final[frozenset[str]] = frozenset({"k", "N", "idx_norm", "u", "beat", "energy", "pi"})

#: 白名单函数与严格参数个数映射
ALLOWED_FUNC_ARITY: Final[dict[str, int]] = {
    "sin": 1,
    "cos": 1,
    "tan": 1,
    "abs": 1,
    "sqrt": 1,
    "exp": 1,
    "sign": 1,
    "min": 2,
    "max": 2,
    "pow": 2,
    "clamp": 3,
    "lerp": 3,
    "smoothstep": 3,
}

#: AST 防滥用硬上限
MAX_AST_NODES: Final[int] = 128
MAX_AST_DEPTH: Final[int] = 24
MAX_LITERAL_EXPONENT: Final[float] = 12.0
_RUNTIME_EXPONENT_CAP: Final[float] = 6.0
_VALUE_MAG_CAP: Final[float] = 1.0e5

#: 扩展轨余光走廊安全内边距（均严格位于神圣中央落键区之外，源自契约常量）
_EDGE_X_MIN_PX: Final[float] = 0.68 * float(RPE_STAGE_HALF_WIDTH)
_EDGE_X_MAX_PX: Final[float] = float(PERIPHERAL_OUTER_X_PX)
_EDGE_Y_MAX_PX: Final[float] = 0.85 * float(RPE_STAGE_HALF_HEIGHT)

_SKY_Y_MIN_PX: Final[float] = 0.58 * float(RPE_STAGE_HALF_HEIGHT)
_SKY_Y_MAX_PX: Final[float] = 0.94 * float(RPE_STAGE_HALF_HEIGHT)
_SKY_X_MAX_PX: Final[float] = 0.92 * float(RPE_STAGE_HALF_WIDTH)

_CORNER_X_MIN_PX: Final[float] = 0.68 * float(RPE_STAGE_HALF_WIDTH)
_CORNER_X_MAX_PX: Final[float] = 0.95 * float(RPE_STAGE_HALF_WIDTH)
_CORNER_Y_MIN_PX: Final[float] = 0.56 * float(RPE_STAGE_HALF_HEIGHT)
_CORNER_Y_MAX_PX: Final[float] = 0.92 * float(RPE_STAGE_HALF_HEIGHT)

_SHUTTER_Y_MIN_PX: Final[float] = 0.88 * float(RPE_STAGE_HALF_HEIGHT)
_SHUTTER_Y_MAX_PX: Final[float] = 0.97 * float(RPE_STAGE_HALF_HEIGHT)
_SHUTTER_X_MAX_PX: Final[float] = 0.25 * float(RPE_STAGE_HALF_WIDTH)

_SACRED_BOTTOM_Y_PX: Final[float] = -0.80 * float(RPE_STAGE_HALF_HEIGHT)


class ExprSandboxError(ValueError):
    """AST 公式沙盒校验或求值异常（非法语法、禁用节点、超限指数等）。"""


@dataclass(frozen=True, slots=True)
class EvaluatedParametricTracks:
    """向量化求值后的多线参数化轨迹（形状 `(n_lines, n_samples)`）。"""

    t_rel_s: NDArray[np.float64]
    x_px: NDArray[np.float64]
    y_px: NDArray[np.float64]
    rot_deg: NDArray[np.float64]
    alpha: NDArray[np.float64]
    scale_x: NDArray[np.float64] | None
    scale_y: NDArray[np.float64] | None


def _literal_numeric_value(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        if isinstance(node.value, bool):
            return None
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd | ast.USub):
        inner = _literal_numeric_value(node.operand)
        if inner is None:
            return None
        return -inner if isinstance(node.op, ast.USub) else inner
    return None


def _check_node(node: ast.AST, depth: int, counter: list[int]) -> None:
    counter[0] += 1
    if counter[0] > MAX_AST_NODES:
        raise ExprSandboxError(f"表达式 AST 节点数超过上限 {MAX_AST_NODES}")
    if depth > MAX_AST_DEPTH:
        raise ExprSandboxError(f"表达式 AST 嵌套深度超过上限 {MAX_AST_DEPTH}")

    if isinstance(node, ast.Expression):
        _check_node(node.body, depth + 1, counter)
        return
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int | float):
            raise ExprSandboxError(f"仅允许实数常量，拒绝：{node.value!r}")
        if not math.isfinite(float(node.value)):
            raise ExprSandboxError(f"禁止非有限数值常量：{node.value!r}")
        return
    if isinstance(node, ast.Name):
        if not isinstance(node.ctx, ast.Load) or node.id not in ALLOWED_VARS:
            raise ExprSandboxError(f"未授权变量名：{node.id!r}")
        return
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, ast.UAdd | ast.USub):
            raise ExprSandboxError(f"不支持的一元运算符：{type(node.op).__name__}")
        _check_node(node.operand, depth + 1, counter)
        return
    if isinstance(node, ast.BinOp):
        _check_binop(node, depth, counter)
        return
    if isinstance(node, ast.Call):
        _check_call(node, depth, counter)
        return
    raise ExprSandboxError(f"沙盒拒绝的 AST 节点类型：{type(node).__name__}")


def _check_binop(node: ast.BinOp, depth: int, counter: list[int]) -> None:
    if not isinstance(node.op, ast.Add | ast.Sub | ast.Mult | ast.Div | ast.Mod | ast.Pow):
        raise ExprSandboxError(f"不支持的二元运算符：{type(node.op).__name__}")
    if isinstance(node.op, ast.Pow):
        lit_exp = _literal_numeric_value(node.right)
        if lit_exp is not None and abs(lit_exp) > MAX_LITERAL_EXPONENT:
            raise ExprSandboxError(f"幂指数 {lit_exp} 超出安全上限 {MAX_LITERAL_EXPONENT}")
    _check_node(node.left, depth + 1, counter)
    _check_node(node.right, depth + 1, counter)


def _check_call(node: ast.Call, depth: int, counter: list[int]) -> None:
    if not isinstance(node.func, ast.Name):
        raise ExprSandboxError("仅允许直接调用白名单数学函数，禁止属性/间接调用")
    fn_name = node.func.id
    if fn_name not in ALLOWED_FUNC_ARITY:
        raise ExprSandboxError(f"未授权函数调用：{fn_name!r}")
    if node.keywords:
        raise ExprSandboxError(f"函数 {fn_name!r} 禁止关键字参数")
    expected = ALLOWED_FUNC_ARITY[fn_name]
    if len(node.args) != expected:
        raise ExprSandboxError(f"函数 {fn_name!r} 需要 {expected} 个参数，得到 {len(node.args)}")
    if fn_name == "pow":
        lit_exp = _literal_numeric_value(node.args[1])
        if lit_exp is not None and abs(lit_exp) > MAX_LITERAL_EXPONENT:
            raise ExprSandboxError(f"pow 指数 {lit_exp} 超出安全上限 {MAX_LITERAL_EXPONENT}")
    for arg in node.args:
        _check_node(arg, depth + 1, counter)


def validate_expr(expr: str) -> ast.Expression:
    """解析并严格验证单个数学表达式，返回安全 `ast.Expression` 语法树。"""
    cleaned = expr.strip()
    if not cleaned or len(cleaned) > PARAMETRIC_MAX_EXPR_LEN:
        raise ExprSandboxError(
            f"表达式长度非法（需在 1..{PARAMETRIC_MAX_EXPR_LEN} 字符之间，得到 {len(cleaned)}）"
        )
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ExprSandboxError(f"表达式语法错误：{exc.msg}") from exc
    _check_node(tree, 0, [0])
    return tree


def _safe_div(num: NDArray[np.float64], den: NDArray[np.float64]) -> NDArray[np.float64]:
    safe_d = np.where(np.abs(den) < 1e-6, np.where(den < 0.0, -1e-6, 1e-6), den)
    return np.clip(num / safe_d, -_VALUE_MAG_CAP, _VALUE_MAG_CAP)


def _safe_pow(base: NDArray[np.float64], exp: NDArray[np.float64]) -> NDArray[np.float64]:
    clamped_exp = np.clip(exp, -_RUNTIME_EXPONENT_CAP, _RUNTIME_EXPONENT_CAP)
    abs_base = np.maximum(np.abs(base), 1e-6)
    is_int = np.abs(clamped_exp - np.round(clamped_exp)) < 1e-6
    int_exp = np.round(clamped_exp)
    mag = np.power(np.minimum(abs_base, 1.0e3), clamped_exp)
    neg_sign = np.where((base < 0.0) & is_int & ((np.abs(int_exp) % 2.0) == 1.0), -1.0, 1.0)
    return np.asarray(np.clip(neg_sign * mag, -_VALUE_MAG_CAP, _VALUE_MAG_CAP), dtype=np.float64)


def _eval_clamp(args: list[NDArray[np.float64]]) -> NDArray[np.float64]:
    return np.asarray(
        np.clip(args[0], np.minimum(args[1], args[2]), np.maximum(args[1], args[2])),
        dtype=np.float64,
    )


def _eval_lerp(args: list[NDArray[np.float64]]) -> NDArray[np.float64]:
    t = np.clip(args[2], 0.0, 1.0)
    return np.asarray(args[0] + (args[1] - args[0]) * t, dtype=np.float64)


def _eval_smoothstep(args: list[NDArray[np.float64]]) -> NDArray[np.float64]:
    t = np.clip(_safe_div(args[2] - args[0], args[1] - args[0]), 0.0, 1.0)
    return np.asarray(t * t * (3.0 - 2.0 * t), dtype=np.float64)


_FUNC_DISPATCH: Final[dict[str, Callable[[list[NDArray[np.float64]]], NDArray[np.float64]]]] = {
    "sin": lambda a: np.asarray(np.sin(a[0]), dtype=np.float64),
    "cos": lambda a: np.asarray(np.cos(a[0]), dtype=np.float64),
    "tan": lambda a: np.asarray(np.clip(np.tan(a[0]), -20.0, 20.0), dtype=np.float64),
    "abs": lambda a: np.asarray(np.abs(a[0]), dtype=np.float64),
    "sqrt": lambda a: np.asarray(np.sqrt(np.maximum(a[0], 0.0)), dtype=np.float64),
    "exp": lambda a: np.asarray(np.exp(np.clip(a[0], -20.0, 20.0)), dtype=np.float64),
    "sign": lambda a: np.asarray(np.sign(a[0]), dtype=np.float64),
    "min": lambda a: np.asarray(np.minimum(a[0], a[1]), dtype=np.float64),
    "max": lambda a: np.asarray(np.maximum(a[0], a[1]), dtype=np.float64),
    "pow": lambda a: _safe_pow(a[0], a[1]),
    "clamp": _eval_clamp,
    "lerp": _eval_lerp,
    "smoothstep": _eval_smoothstep,
}


def _eval_call(fn_name: str, args: list[NDArray[np.float64]]) -> NDArray[np.float64]:
    fn = _FUNC_DISPATCH.get(fn_name)
    if fn is None:
        raise ExprSandboxError(f"未知函数：{fn_name!r}")
    return fn(args)


def _eval_binop(
    op: ast.operator, lhs: NDArray[np.float64], rhs: NDArray[np.float64]
) -> NDArray[np.float64]:
    if isinstance(op, ast.Add):
        return np.asarray(np.clip(lhs + rhs, -_VALUE_MAG_CAP, _VALUE_MAG_CAP), dtype=np.float64)
    if isinstance(op, ast.Sub):
        return np.asarray(np.clip(lhs - rhs, -_VALUE_MAG_CAP, _VALUE_MAG_CAP), dtype=np.float64)
    if isinstance(op, ast.Mult):
        return np.asarray(np.clip(lhs * rhs, -_VALUE_MAG_CAP, _VALUE_MAG_CAP), dtype=np.float64)
    if isinstance(op, ast.Div):
        return _safe_div(lhs, rhs)
    if isinstance(op, ast.Mod):
        safe_r = np.where(np.abs(rhs) < 1e-6, 1.0, rhs)
        return np.asarray(np.mod(lhs, safe_r), dtype=np.float64)
    return _safe_pow(lhs, rhs)


def _eval_ast(
    node: ast.AST,
    env: dict[str, NDArray[np.float64]],
    shape: tuple[int, int],
) -> NDArray[np.float64]:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body, env, shape)
    if isinstance(node, ast.Constant):
        assert isinstance(node.value, int | float)
        return np.full(shape, float(node.value), dtype=np.float64)
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.UnaryOp):
        val = _eval_ast(node.operand, env, shape)
        return -val if isinstance(node.op, ast.USub) else val
    if isinstance(node, ast.BinOp):
        return _eval_binop(
            node.op, _eval_ast(node.left, env, shape), _eval_ast(node.right, env, shape)
        )
    if isinstance(node, ast.Call):
        assert isinstance(node.func, ast.Name)
        return _eval_call(node.func.id, [_eval_ast(arg, env, shape) for arg in node.args])
    raise ExprSandboxError(f"求值期遇到非法节点：{type(node).__name__}")


def eval_validated_expr(
    expr: str,
    env: dict[str, NDArray[np.float64]],
    shape: tuple[int, int],
) -> NDArray[np.float64]:
    """校验并向量化求值单个表达式，清除任何非有限异常值。"""
    tree = validate_expr(expr)
    raw = _eval_ast(tree, env, shape)
    return np.nan_to_num(raw, nan=0.0, posinf=_VALUE_MAG_CAP, neginf=-_VALUE_MAG_CAP).astype(
        np.float64
    )


def is_point_outside_sacred_center(x_px: float, y_px: float) -> bool:
    """校验坐标点是否严格避开屏幕中央落键神圣区。"""
    return (
        abs(float(x_px)) >= float(PERIPHERAL_INNER_X_PX)
        or float(y_px) >= float(PERIPHERAL_SKY_Y_MIN_PX)
        or float(y_px) <= _SACRED_BOTTOM_Y_PX
    )


def is_point_in_peripheral_zone(x_px: float, y_px: float, zone: PeripheralZone) -> bool:
    """校验单点是否严格落于指定的余光走廊之内（且绝不侵入中央神圣区）。"""
    ax, y = abs(float(x_px)), float(y_px)
    if zone is PeripheralZone.LEFT_RIGHT_EDGES:
        return (
            float(PERIPHERAL_INNER_X_PX) <= ax <= _EDGE_X_MAX_PX + 1.0
            and abs(y) <= _EDGE_Y_MAX_PX + 1.0
        )
    if zone is PeripheralZone.TOP_SKY_MARGIN:
        return (
            float(PERIPHERAL_SKY_Y_MIN_PX) <= y <= float(PERIPHERAL_SKY_Y_MAX_PX) + 1.0
            and ax <= _SKY_X_MAX_PX + 1.0
        )
    if zone is PeripheralZone.OUTER_CORNERS:
        return (
            float(PERIPHERAL_INNER_X_PX) <= ax <= _CORNER_X_MAX_PX + 1.0
            and float(PERIPHERAL_SKY_Y_MIN_PX) <= abs(y) <= _CORNER_Y_MAX_PX + 1.0
        )
    return (
        _SHUTTER_Y_MIN_PX - 1.0 <= abs(y) <= _SHUTTER_Y_MAX_PX + 1.0
        and ax <= _SHUTTER_X_MAX_PX + 1.0
    )


def project_to_peripheral_zone(
    x_px: NDArray[np.float64],
    y_px: NDArray[np.float64],
    rot_deg: NDArray[np.float64],
    zone: PeripheralZone,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """将任意轨迹强制投影进指定 `PeripheralZone` 余光走廊，彻底消除中央侵入风险。"""
    n_lines = int(x_px.shape[0])
    default_x_sgn = np.where((np.arange(n_lines) % 2) == 0, -1.0, 1.0)[:, None]
    default_y_sgn = np.where(((np.arange(n_lines) // 2) % 2) == 0, 1.0, -1.0)[:, None]
    sgn_x = np.where(np.abs(x_px) < 1e-3, default_x_sgn, np.sign(x_px))
    sgn_y = np.where(np.abs(y_px) < 1e-3, default_y_sgn, np.sign(y_px))

    if zone is PeripheralZone.LEFT_RIGHT_EDGES:
        px = sgn_x * np.clip(np.abs(x_px), _EDGE_X_MIN_PX, _EDGE_X_MAX_PX)
        py = np.clip(y_px, -_EDGE_Y_MAX_PX, _EDGE_Y_MAX_PX)
        return px, py, np.clip(rot_deg, -180.0, 180.0)
    if zone is PeripheralZone.TOP_SKY_MARGIN:
        px = np.clip(x_px, -_SKY_X_MAX_PX, _SKY_X_MAX_PX)
        py = np.clip(np.abs(y_px), _SKY_Y_MIN_PX, _SKY_Y_MAX_PX)
        return px, py, np.clip(rot_deg, -180.0, 180.0)
    if zone is PeripheralZone.OUTER_CORNERS:
        px = sgn_x * np.clip(np.abs(x_px), _CORNER_X_MIN_PX, _CORNER_X_MAX_PX)
        py = sgn_y * np.clip(np.abs(y_px), _CORNER_Y_MIN_PX, _CORNER_Y_MAX_PX)
        return px, py, np.clip(rot_deg, -180.0, 180.0)
    px = np.clip(x_px, -_SHUTTER_X_MAX_PX, _SHUTTER_X_MAX_PX)
    py = sgn_y * np.clip(np.abs(y_px), _SHUTTER_Y_MIN_PX, _SHUTTER_Y_MAX_PX)
    return px, py, np.clip(rot_deg, -6.0, 6.0)


def _clamp_extended_scales(
    scale_x: NDArray[np.float64] | None,
    scale_y: NDArray[np.float64] | None,
    zone: PeripheralZone,
    shape: tuple[int, int],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    bounds: dict[PeripheralZone, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
        PeripheralZone.LEFT_RIGHT_EDGES: ((0.020, 0.085, 0.045), (0.8, 3.2, 1.8)),
        PeripheralZone.TOP_SKY_MARGIN: ((0.018, 0.090, 0.042), (0.8, 3.0, 1.6)),
        PeripheralZone.OUTER_CORNERS: ((0.018, 0.060, 0.032), (0.8, 2.8, 1.8)),
        PeripheralZone.TOP_BOTTOM_SHUTTER: ((0.22, 0.42, 0.30), (3.5, 9.5, 6.0)),
    }
    (sx_lo, sx_hi, sx_def), (sy_lo, sy_hi, sy_def) = bounds[zone]
    out_sx = (
        np.clip(scale_x, sx_lo, sx_hi)
        if scale_x is not None
        else np.full(shape, sx_def, dtype=np.float64)
    )
    out_sy = (
        np.clip(scale_y, sy_lo, sy_hi)
        if scale_y is not None
        else np.full(shape, sy_def, dtype=np.float64)
    )
    return out_sx, out_sy


def evaluate_parametric_spec(
    spec: ParametricExprSpec,
    *,
    duration_s: float,
    bpm_approx: float = 120.0,
    energy_fn: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
    channel: VisualChannel = VisualChannel.CLASSIC,
    peripheral_zone: PeripheralZone | None = None,
    alpha_cap: float | None = None,
) -> EvaluatedParametricTracks:
    """在 AST 沙盒中安全求值 `ParametricExprSpec`，输出经物理与余光护栏钳位的轨迹阵列。"""
    if duration_s <= 0.02:
        raise ExprSandboxError(f"duration_s 必须大于 0.02，得到 {duration_s}")
    if channel is VisualChannel.EXTENDED and peripheral_zone is None:
        raise ExprSandboxError("EXTENDED 通道求值必须指定 peripheral_zone")

    n_lines = int(spec.n_lines)
    n_samples = max(3, min(129, round(duration_s * float(spec.sample_hz)) + 1))
    t_rel_s = np.linspace(0.0, float(duration_s), n_samples, dtype=np.float64)
    u_1d = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
    beat_1d = t_rel_s * (max(float(bpm_approx), 30.0) / 60.0)
    energy_1d = (
        np.clip(np.asarray(energy_fn(t_rel_s), dtype=np.float64), 0.0, 1.0)
        if energy_fn is not None
        else np.full(n_samples, 0.5, dtype=np.float64)
    )

    k_col = np.arange(n_lines, dtype=np.float64)[:, None]
    shape = (n_lines, n_samples)
    env: dict[str, NDArray[np.float64]] = {
        "k": np.broadcast_to(k_col, shape).copy(),
        "N": np.full(shape, float(n_lines), dtype=np.float64),
        "idx_norm": np.broadcast_to(k_col / float(max(n_lines - 1, 1)), shape).copy(),
        "u": np.broadcast_to(u_1d[None, :], shape).copy(),
        "beat": np.broadcast_to(beat_1d[None, :], shape).copy(),
        "energy": np.broadcast_to(energy_1d[None, :], shape).copy(),
        "pi": np.full(shape, math.pi, dtype=np.float64),
    }

    x_px = eval_validated_expr(spec.x_expr, env, shape)
    y_px = eval_validated_expr(spec.y_expr, env, shape)
    rot_deg = eval_validated_expr(spec.rot_expr, env, shape)
    alpha = eval_validated_expr(spec.alpha_expr, env, shape)

    if channel is VisualChannel.CLASSIC:
        max_x = 1.15 * float(RPE_STAGE_HALF_WIDTH)
        max_y = 1.15 * float(RPE_STAGE_HALF_HEIGHT)
        lim_a = float(RPE_ALPHA_MAX) if alpha_cap is None else min(float(RPE_ALPHA_MAX), alpha_cap)
        return EvaluatedParametricTracks(
            t_rel_s=t_rel_s,
            x_px=np.clip(x_px, -max_x, max_x),
            y_px=np.clip(y_px, -max_y, max_y),
            rot_deg=np.clip(rot_deg, -720.0, 720.0),
            alpha=np.clip(alpha, 0.0, lim_a),
            scale_x=None,
            scale_y=None,
        )

    assert peripheral_zone is not None
    raw_sx = (
        eval_validated_expr(spec.scale_x_expr, env, shape)
        if spec.scale_x_expr is not None
        else None
    )
    raw_sy = (
        eval_validated_expr(spec.scale_y_expr, env, shape)
        if spec.scale_y_expr is not None
        else None
    )
    px, py, prot = project_to_peripheral_zone(x_px, y_px, rot_deg, peripheral_zone)
    sx, sy = _clamp_extended_scales(raw_sx, raw_sy, peripheral_zone, shape)
    lim_ext_a = (
        float(EXTENDED_MAX_ALPHA)
        if alpha_cap is None
        else min(float(EXTENDED_MAX_ALPHA), float(alpha_cap))
    )
    return EvaluatedParametricTracks(
        t_rel_s=t_rel_s,
        x_px=px,
        y_px=py,
        rot_deg=prot,
        alpha=np.clip(alpha, 0.0, lim_ext_a),
        scale_x=sx,
        scale_y=sy,
    )


__all__ = [
    "ALLOWED_FUNC_ARITY",
    "ALLOWED_VARS",
    "MAX_AST_DEPTH",
    "MAX_AST_NODES",
    "MAX_LITERAL_EXPONENT",
    "EvaluatedParametricTracks",
    "ExprSandboxError",
    "eval_validated_expr",
    "evaluate_parametric_spec",
    "is_point_in_peripheral_zone",
    "is_point_outside_sacred_center",
    "project_to_peripheral_zone",
    "validate_expr",
]
