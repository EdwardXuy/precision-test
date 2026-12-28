"""行级纯日志打印改动过滤（PR diff 解析侧排除场景之一）。

在 Python 产品文件的变更组分类阶段（``diff_parser._classify_candidate_pairs``）
判定变更组是否为纯日志改动；判定为纯日志的变更组不贡献受影响 base 行号，
且不影响同文件其它变更组已记录的锚点。判定均需 base 文本，无 base 文本时保留：

- 纯插入组：将新增行精确插到 base 插入位置 a 之后重建源码，新增的非空非注释
  行在重建后 AST 中全部构成独立的日志调用语句（``logger.*`` / ``print``）或
  logging/loguru 绝对导入语句，且不与其它简单语句或复合语句头共享行号。
  插入到函数实参列表、列表字面量或多行字符串内部的新增行不满足该条件。
- 删除/替换组：被删的非注释代码行全部落在 base 独立日志语句行区间内（不含
  与其它简单语句或复合语句头共享行号的行），且新增侧为空、纯注释或同样为
  可独立解析的纯日志语句块。
- 日志调用参数含函数调用、下标、海象赋值、解包等求值副作用表达式时，不视为
  纯日志语句。
"""

import ast
import textwrap

_LOG_METHODS = frozenset({
    "debug", "info", "warning", "warn", "error", "exception",
    "critical", "fatal", "trace", "notice", "success", "log",
})
_LOGGER_NAMES = frozenset({"logger", "_logger", "log", "logging", "loguru"})
_LOG_MODULES = ("logging", "loguru")


def _is_logger_expr(node: ast.expr) -> bool:
    """判断调用接收者是否为 logger/logging/loguru（支持 self.logger、a.b.logger 等）。"""
    if isinstance(node, ast.Name):
        return node.id.lower() in _LOGGER_NAMES
    if isinstance(node, ast.Attribute):
        return node.attr.lower() in _LOGGER_NAMES or _is_logger_expr(node.value)
    if isinstance(node, ast.Call):
        # logging.getLogger(__name__).info(...) 形式
        return (
            isinstance(node.func, ast.Attribute)
            and node.func.attr in ("getLogger", "get_logger")
            and _is_logger_expr(node.func.value)
        )
    return False


#: 日志参数中可能改变程序状态或抛异常、存在求值副作用的表达式节点（保守保留锚点）。
#: 不禁止普通变量/常量/简单属性访问，避免把主流 ``logger.info("x=%s", x)`` 排除在外。
_UNSAFE_LOG_ARG_NODES = (
    ast.Call, ast.Subscript, ast.NamedExpr, ast.Await, ast.Yield, ast.YieldFrom,
    ast.Starred,
)


def _has_side_effect_args(call: ast.Call) -> bool:
    """日志调用参数是否含函数调用、下标、海象赋值、解包等副作用表达式。"""
    if any(kw.arg is None for kw in call.keywords):  # **kwargs 解包
        return True
    values = list(call.args) + [kw.value for kw in call.keywords]
    for v in values:
        for sub in ast.walk(v):
            if isinstance(sub, _UNSAFE_LOG_ARG_NODES):
                return True
    return False


def _is_log_call(node: ast.expr) -> bool:
    """是否为裸 print(...) 或 logger/logging 系列级别调用，且参数无求值副作用。"""
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Name):
        is_log = func.id == "print"
    elif isinstance(func, ast.Attribute):
        is_log = func.attr.lower() in _LOG_METHODS and _is_logger_expr(func.value)
    else:
        is_log = False
    return is_log and not _has_side_effect_args(node)


def _is_log_import(node: ast.stmt) -> bool:
    """是否仅为 logging / loguru 绝对库的 import 语句（排除相对导入）。"""
    if isinstance(node, ast.Import):
        return all(
            any(a.name == m or a.name.startswith(m + ".") for m in _LOG_MODULES)
            for a in node.names
        )
    if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        return any(node.module == m or node.module.startswith(m + ".") for m in _LOG_MODULES)
    return False


def _parse_statements(texts) -> list[ast.stmt] | None:
    """把一组 diff 行文本解析为完整 Python 语句列表。

    空行与 # 注释行不参与解析（也不阻断日志组）；解析失败（含多行调用的
    残缺片段、混入非语句文本）返回 None，调用方据此保守保留锚点。
    """
    meaningful = [t for t in texts if t and t.strip() and not t.strip().startswith("#")]
    if not meaningful:
        return None
    block = textwrap.dedent("\n".join(meaningful))
    try:
        tree = ast.parse(block)
    except (SyntaxError, ValueError):
        return None
    return tree.body


def is_log_insert_lines(texts) -> bool:
    """新增行文本自身是否全部为完整日志调用语句或日志库 import。

    仅作低成本初筛；真正过滤前还须用 ``is_log_insert_at_base`` 确认
    这些行放进上下文后依然是独立语句（而非列表元素/实参/字符串文本）。
    """
    stmts = _parse_statements(texts)
    if not stmts:
        return False
    return all(
        (isinstance(s, ast.Expr) and _is_log_call(s.value)) or _is_log_import(s)
        for s in stmts
    )


#: 复合语句类型集合：行号统计只取语句头部行，不取覆盖整个语句体的 end_lineno；
#: 按当前 Python 版本提供的 AST 节点类型动态构造（兼容无 Match / TryStar 的版本）。
_COMPOUND_TYPES = tuple(
    cls for cls in (
        getattr(ast, name, None)
        for name in (
            "If", "For", "AsyncFor", "While", "With", "AsyncWith",
            "Try", "TryStar", "FunctionDef", "AsyncFunctionDef",
            "ClassDef", "Match",
        )
    ) if cls is not None
)


def _stmt_line_sets(tree: ast.AST) -> tuple[set[int], set[int], set[int]]:
    """返回 (独立日志语句行集合, 其它简单语句行集合, 复合语句/except 头行集合)。"""
    log_lines: set[int] = set()
    other_lines: set[int] = set()
    header_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, _COMPOUND_TYPES) or isinstance(node, ast.ExceptHandler):
            body = getattr(node, "body", None) or []
            first_lineno = getattr(body[0], "lineno", None) if body else None
            header_end = first_lineno if first_lineno and first_lineno > node.lineno else node.lineno + 1
            header_lines.update(range(node.lineno, header_end))
        elif isinstance(node, ast.stmt):
            end = node.end_lineno or node.lineno
            if (isinstance(node, ast.Expr) and _is_log_call(node.value)) or _is_log_import(node):
                log_lines.update(range(node.lineno, end + 1))
            else:
                other_lines.update(range(node.lineno, end + 1))
    return log_lines, other_lines, header_lines


def is_log_insert_at_base(texts, a: int, base_text: str | None) -> bool:
    """确认纯插入组在 base 的精确位置 a 之后插入后，插入行确实构成独立日志语句。

    a 为插入位置上方最近的 base 行号（来自 diff_parser 的 base_no-1），无需
    模糊匹配 hunk。把 texts 精确插入后重新 ast.parse 并检查行覆盖：
    - 拦截插入到 ``do_stuff(arg1,)`` 实参列表 / ``[1,]`` 列表字面量中
      （无尾逗号时语法完全合法，但会改变函数入参或列表内容）的情况；
    - 拦截插入到多行非 docstring 字符串文本内部的情况；
    - 拦截同一行还有其它非日志简单语句（如分号分隔）或复合语句头的情况。
    无 base_text 或重建后语法解析失败时返回 False（保守保留锚点）。
    """
    if base_text is None or not texts or not is_log_insert_lines(texts):
        return False
    base_lines = base_text.splitlines()
    if a < 0 or a > len(base_lines):
        return False
    ins_start = a + 1
    merged = base_lines[:a] + list(texts) + base_lines[a:]
    try:
        tree = ast.parse("\n".join(merged))
    except (SyntaxError, ValueError):
        return False

    log_stmt_lines, other_simple_stmt_lines, header_lines = _stmt_line_sets(tree)
    meaningful_added = [
        n for n, t in enumerate(texts, ins_start)
        if t.strip() and not t.strip().startswith("#")
    ]
    return bool(meaningful_added) and all(
        n in log_stmt_lines and n not in other_simple_stmt_lines and n not in header_lines
        for n in meaningful_added
    )


def collect_log_line_numbers(base_text: str) -> set[int]:
    """返回 base 源码中独立日志语句覆盖的行号（含多行调用的参数续行）。

    剔除与其它简单语句同行（如 ``y = compute(x); logger.info("a")``）或与
    复合语句头同行（如 ``if cond: logger.info("x")``）的行，保证整行删除/
    替换时不会连带抹掉同一行上的业务代码锚点。
    """
    tree = ast.parse(base_text)
    log_lines, other_lines, header_lines = _stmt_line_sets(tree)
    return log_lines - other_lines - header_lines


def is_log_deletion_group(
    code_dels: list[int],
    add_texts,
    log_base_lines: set[int],
) -> bool:
    """删除/替换组是否为纯日志改动（code_dels 已剔除注释/docstring 行）。

    - code_dels 必须非空且全部位于 base 日志语句行号集合内；
    - 新增侧要么为空/纯注释，要么整体也能解析为纯日志语句块。
    """
    if not code_dels or not log_base_lines:
        return False
    if not all(n in log_base_lines for n in code_dels):
        return False
    adds = [t for t in add_texts if t and t.strip()]
    if not adds or all(t.strip().startswith("#") for t in adds):
        return True
    return is_log_insert_lines(add_texts)
