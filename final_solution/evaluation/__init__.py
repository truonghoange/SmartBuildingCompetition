"""Gói Kiểm thử, Chia tập chống rò rỉ và Đánh giá chuẩn (`final_solution.evaluation`) — PHẦN 3 (CHÂU)."""

from .splits import DEV_SCENS, HOLDOUT_SCENS, STRESS_SCENS, VAL_SCENS, get_split

__all__ = ["DEV_SCENS", "VAL_SCENS", "HOLDOUT_SCENS", "STRESS_SCENS", "get_split"]
