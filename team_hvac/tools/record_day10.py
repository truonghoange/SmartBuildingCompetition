"""Add verified Day 9 and Day 10 results to the experiment journal as jobs finish."""

from datetime import datetime, timedelta, timezone

from team_hvac.rl.run_day10 import DAY9, DAY10, wait_for
from team_hvac.rl.run_e2 import ROOT
from team_hvac.tools.plot_day8 import climate_figure


def append_result(title, lines):
    journal = ROOT / "team_hvac/docs/nhat_ky.md"
    text = journal.read_text(encoding="utf-8")
    if title in text:
        return
    marker = "## Đọc trước nhánh nâng cấp"
    timestamp = datetime.now(timezone(timedelta(hours=7))).strftime("%H:%M %d/%m/%Y")
    result = f"{title}\n\nCập nhật từ kết quả chạy máy lúc {timestamp} (giờ Việt Nam).\n\n"
    result += "\n".join(f"- {line}" for line in lines)
    updated = text.replace(marker, f"{result}\n\n{marker}", 1)
    if updated == text:
        raise ValueError("Could not locate the journal result section")
    temp = journal.with_suffix(".tmp")
    temp.write_text(updated, encoding="utf-8")
    temp.replace(journal)


def main():
    day9 = wait_for(DAY9 / "comparison.json")
    climate_figure()
    scores = day9["mean_scores"]
    parity = day9["notebook_verification"]
    max_error = max(row["max_action_error"] for row in parity.values())
    p95 = max(row["p95_policy_ms"] for row in parity.values())
    e2c = day9["e2c_training_selection"]
    append_result("## Ngày 9 — Kết quả Val-Full", [
        f"Chấm cặp trên 10 kịch bản × 8.640 bước. PID nền `{scores['pid_best']:.6f}`, "
        f"E2a `{scores['e2a']:.6f}`, E2c `{scores['e2c']:.6f}`. Chọn `{day9['g4_candidate']}` cho G4 "
        "theo điểm nhỏ nhất. [Số liệu](../results/day9/comparison.json) · [Biểu đồ](../results/day9/val_full_by_climate.png)",
        f"E2c dừng sau {e2c['completed_updates']} update và chọn mốc {e2c['update']} theo Val-Fast. "
        "[Quyết định kéo dài hoặc dừng](../results/day8/e2c/selection.json)",
        f"Notebook của residual `{day9['best_residual']}` khớp simulator với sai số lệnh tối đa `{max_error:.3g}`. "
        f"P95 suy luận gồm cả PID tối đa `{p95:.3f} ms` trong hai lượt local. "
        "[Notebook](../results/day9/Residual_Val_Full_Winner.ipynb)",
    ])
    day10 = wait_for(DAY10 / "holdout_comparison.json")
    scores = ", ".join(f"`{name}` `{row['mean_score']:.6f}`" for name, row in day10["scores"].items())
    plan = wait_for(DAY10 / "submission_plan.json")
    kaggle = ("G4 giữ nguyên PID đã nộp. Tái sử dụng điểm Kaggle `0,07231` của Submission #2."
              if plan["status"] == "reuse_identical_pid_submission"
              else "Notebook Submission #3 đã được chuẩn bị và phải được duyệt tệp cụ thể trước khi tải lên.")
    append_result("## Ngày 10 — Kết quả Hold-out", [
        "Đã khóa G4 trên Val-Full trước khi mở Hold-out. Không dùng Hold-out để đổi cấu hình. "
        "[Khóa G4](../results/day10/g4_lock.json)",
        f"Đã chấm 10 kịch bản mới × 8.640 bước. Điểm trung bình gồm {scores}. "
        "[Bảng đối chiếu](../results/day10/holdout_comparison.json)",
        kaggle,
    ])
    print("Recorded Day 9 and Day 10 results in the team journal.", flush=True)


if __name__ == "__main__":
    main()
