"""PR diff 解析侧排除场景集合。

集中存放「不构成实质代码变更、无需推荐测试用例」的行级判定逻辑，与
Map 构建侧的 noise_filter.py（过滤覆盖率行号中的不可执行行）区分：

- diff_parser.py : 行级变更场景排除（纯注释/docstring、纯类型注解、
                  首次新增变量绑定、定义间空行、新增 def/class、新文件，
                  以及调用 log_filter 做行级纯日志过滤）
- log_filter.py  : 行级日志打印改动过滤（按变更组跳过纯日志新增/替换/删除）
"""

from . import diff_parser, log_filter
from .log_filter import (
    is_log_deletion_group,
    is_log_insert_at_base,
    is_log_insert_lines,
)

__all__ = [
    "diff_parser",
    "log_filter",
    "is_log_insert_lines",
    "is_log_insert_at_base",
    "is_log_deletion_group",
]
