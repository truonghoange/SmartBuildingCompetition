"""Audit existing evidence and produce the day 11-14 research handover.

No controller tuning, network writes, or changes to starter-kit are performed.
"""

import csv
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/day14"
FIG = OUT / "figures"
EVIDENCE = ROOT / "team_hvac/results/day13"


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def evidence():
    import math
    from io import StringIO
    from zipfile import ZipFile
    splits = read("day3/input/splits.json")
    for left, right in (("dev", "val_full"), ("dev", "holdout"), ("val_full", "holdout")):
        assert not set(splits[left]) & set(splits[right]), (left, right)
    val = read("team_hvac/results/day8/e2a_val_full/scores.json")
    hold = read("team_hvac/results/day10/holdout_comparison.json")
    c = read("team_hvac/results/day8/e2c/val_full.json")
    lock = read("team_hvac/results/day10/g4_lock.json")
    actor_path = ROOT / lock["actor"].replace("\\", "/")
    assert sha(actor_path) == lock["actor_sha256"]
    assert sha(ROOT / "team_hvac/controllers/pid_best_locked.json") == lock["pid_lock_sha256"]
    checks = []
    for key in ("pid_only", "75"):
        assert set(val["scores_by_scenario"]) == set(splits["val_full"])
        computed = mean(row[key] for row in val["scores_by_scenario"].values())
        assert math.isclose(computed, val["mean_scores"][key], abs_tol=1e-12)
        checks.append({"source": "day8/e2a_val_full/scores.json", "key": key, "mean": computed, "n": 10, "steps": 8640})
    for key, report in hold["scores"].items():
        assert set(report["scenarios"]) == set(splits["holdout"])
        assert all(row["steps"] == 8640 and math.isfinite(row["score"]) for row in report["scenarios"].values())
        computed = mean(row["score"] for row in report["scenarios"].values())
        assert math.isclose(computed, report["mean_score"], abs_tol=1e-12)
        checks.append({"source": "day10/holdout_comparison.json", "key": key, "mean": computed, "n": 10, "steps": 8640})
    assert set(c["scenarios"]) == set(splits["val_full"])
    assert math.isclose(mean(r["score"] for r in c["scenarios"].values()), c["mean_score"], abs_tol=1e-12)
    with (ROOT / "day5/output/val_full/val_full_8640_policy.csv").open(encoding="utf-8-sig") as f:
        pid = list(csv.DictReader(f))
    with (ROOT / "day1&2_upload/day2_e0_full_8640_metrics.csv").open(encoding="utf-8-sig") as f:
        e0 = list(csv.DictReader(f))
    for row in e0:
        total = sum(float(row[k]) for k in ("comfort_loss", "energy_loss", "carbon_loss"))
        assert math.isclose(total, -float(row["total_reward"]), rel_tol=1e-6)
    source_csv = ROOT / "day5/output/val_full/val_full_8640_scenario.csv"
    with source_csv.open(encoding="utf-8-sig") as f:
        scenario_rows = list(csv.DictReader(f))
    # A separate independent CSV validates the aggregate PID table.
    policy_field = next(k for k in scenario_rows[0] if k in ("policy", "name"))
    score_field = next(k for k in scenario_rows[0] if k in ("lb", "score", "score_per_step", "LB", "lb_score"))
    for row in pid:
        selected = [r for r in scenario_rows if r[policy_field] == row["policy"]]
        assert len(selected) == 10
        assert math.isclose(mean(float(r[score_field]) for r in selected), float(row["val_full_lb"]), abs_tol=1e-10)
    worst = []
    for split, rows in (("Val-Full", {s: {"score": r["75"]} for s, r in val["scores_by_scenario"].items()}),
                        ("Hold-out", hold["scores"]["e2a"]["scenarios"])):
        worst.extend({"split": split, "scenario": s, "score": r["score"], "steps": 8640, "seed": 42}
                     for s, r in rows.items())
    worst.sort(key=lambda r: r["score"], reverse=True)
    day11 = ROOT / "team_hvac/results/day11"
    day11.mkdir(parents=True, exist_ok=True)
    with (day11 / "worst20.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(worst[0]))
        writer.writeheader()
        writer.writerows(worst)
    leaderboard_zip = ROOT / "team_hvac/results/day12/neurips-2026-smart-buildings.zip"
    with ZipFile(leaderboard_zip) as archive:
        snapshot_name = archive.namelist()[0]
        leaderboard_rows = list(csv.DictReader(StringIO(archive.read(snapshot_name).decode("utf-8-sig"))))
    team = next(r for r in leaderboard_rows if r["TeamId"] == "17403658")
    assert "truonghoangeee" in team["TeamMemberUserNames"].split(",")[-1].strip()
    cutoff = next(r for r in leaderboard_rows if int(r["Rank"]) == 150)
    board = {"source": str(leaderboard_zip.relative_to(ROOT)), "source_sha256": sha(leaderboard_zip),
             "snapshot": snapshot_name, "team": team, "rank150": cutoff, "teams": len(leaderboard_rows),
             "top150_achieved_by_separate_branch": int(team["Rank"]) <= 150}
    write(ROOT / "team_hvac/results/day12/leaderboard.json", board)
    sources = ["day3/input/splits.json", "day1&2_upload/day2_e0_full_8640_metrics.csv", "day5/output/val_full/val_full_8640_policy.csv",
               "day5/output/val_full/val_full_8640_scenario.csv", "team_hvac/results/day7/comparison.json",
               "team_hvac/results/day8/e2a_val_full/scores.json", "team_hvac/results/day8/e2c/val_full.json",
               "team_hvac/results/day8/e2c/selection.json", "team_hvac/results/day10/g4_lock.json",
               "team_hvac/results/day10/holdout_comparison.json", "team_hvac/results/day11/decision.json",
               "team_hvac/results/day12/kaggle_status.json", "team_hvac/results/day12/leaderboard.json"]
    audit = {"status": "passed", "checked_at": datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).isoformat(),
             "checks": checks, "actor_sha256_verified": True, "pid_sha256_verified": True,
             "split_disjointness": True, "pid_csv_crosscheck": "all 8 policies, 80 rows",
             "sources": {p: sha(ROOT / p) for p in sources if (ROOT / p).exists()},
             "limitations": ["Single evaluation seed for final PPO comparisons; no confidence intervals.",
                             "Chau's rerun PID baseline and shipped baseline_returns.json differ; never pool them.",
                             "The separate physics branch previously inspected All-30; its Hold-out is not pristine.",
                             "No Pure-PPO experiment exists in the supplied record; do not invent that ablation."]}
    write(EVIDENCE / "number_audit.json", audit)
    return {"splits": splits, "val": val, "hold": hold, "c": c, "pid": pid, "e0": e0, "worst": worst,
            "comparison": read("team_hvac/results/day7/comparison.json"), "audit": audit, "leaderboard": board}


def figures(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white", "savefig.dpi": 300})
    FIG.mkdir(parents=True, exist_ok=True)
    paths = []

    def finish(fig, name):
        fig.tight_layout()
        path = FIG / name
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

    rows = [r for r in data["pid"] if r["policy"] != "v8_base"]
    labels = ["PID gốc", "Sensor band", "Bỏ setback", "Bỏ setback + worst", "Precondition 60", "Shutdown + cap", "Optuna"]
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    vals = [float(r["val_full_lb"]) for r in rows]
    ax.barh(labels[::-1], vals[::-1], color=["#178a85" if "Precondition" in s else "#667c9c" for s in labels[::-1]])
    ax.set(xlabel="Điểm trung bình (thấp hơn tốt hơn)", title="Ablation PID | Val-Full: 10 kịch bản × 8.640 bước")
    for i, value in enumerate(vals[::-1]):
        ax.text(value + .001, i, f"{value:.4f}", va="center", fontsize=8)
    ax.set_xlim(0, max(vals) * 1.17)
    finish(fig, "01_pid_ablation.png")

    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    for name, run in data["comparison"]["runs"].items():
        points = sorted((int(k), v) for k, v in run["scores_by_update"].items() if k != "pid_only")
        ax.plot([p[0] for p in points], [p[1] for p in points], marker="o", ms=4, label=name)
    ax.axhline(data["comparison"]["pid_only"], color="black", ls="--", lw=1, label="PID nền")
    ax.set(xlabel="PPO update", ylabel="Điểm trung bình", title="Chọn checkpoint | Val-Fast: 5 × 2.016 bước")
    ax.legend(fontsize=8, ncols=2)
    finish(fig, "02_ppo_learning.png")

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3))
    for name, run in data["comparison"]["runs"].items():
        stats = run["train_metrics_mean"]
        axes[0].bar(name.replace("E2", "").replace(" ", "\n"), 100 * stats["joint_clip_fraction"])
        axes[1].bar(name.replace("E2", "").replace(" ", "\n"), stats["effective_action_diff"])
    axes[0].set(ylabel="% transition", title="Clip trên tỷ số chung")
    axes[1].set(ylabel="Trung bình |a cuối - a PID|", title="Mức sửa lệnh thực tế")
    fig.suptitle("Chẩn đoán các lượt train E2a/E2b | seed 42", fontsize=10)
    finish(fig, "03_ppo_diagnostics.png")

    climates = ["atlanta", "denver", "fairbanks", "phoenix", "singapore"]
    fig, ax = plt.subplots(figsize=(8.2, 3.5))
    indices = np.arange(5)
    for offset, key, label, color in ((-.24, "pid_only", "PID nền", "#667c9c"), (0, "75", "E2a", "#178a85"), (.24, "c", "E2c", "#dc9252")):
        vals = [mean((data["c"]["scenarios"][s]["score"] if key == "c" else r[key])
                     for s, r in data["val"]["scores_by_scenario"].items() if f"/{climate}_" in s) for climate in climates]
        ax.bar(indices + offset, vals, width=.23, label=label, color=color)
    ax.set(xticks=indices, xticklabels=[c.title() for c in climates], ylabel="Điểm trung bình",
           title="Tổng quát hóa theo khí hậu | Val-Full: 2 tòa × 8.640 bước/khí hậu")
    ax.legend()
    finish(fig, "04_val_climate.png")

    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    scenarios = data["splits"]["holdout"]
    idx = np.arange(len(scenarios))
    for offset, key, label, color in ((-.25, "pid_water", "PID gốc", "#a9b6c8"), (0, "pid_best", "PID cải tiến", "#667c9c"), (.25, "e2a", "PID + E2a", "#178a85")):
        ax.bar(idx + offset, [data["hold"]["scores"][key]["scenarios"][s]["score"] for s in scenarios], width=.24, label=label, color=color)
    ax.set_xticks(idx, [s.replace("building_train_", "b").replace("/", "\n") for s in scenarios], fontsize=7)
    ax.set(ylabel="Điểm", title="Hold-out sau khóa G4 | 10 kịch bản × 8.640 bước, seed 42")
    ax.legend(ncols=3, fontsize=8)
    finish(fig, "05_holdout.png")

    e4 = [read(f"team_hvac/results/day11/{split}.json") for split in ("dev_fast", "val_fast")]
    fig, ax = plt.subplots(figsize=(8.2, 3.3))
    for offset, scale, color in ((-.16, "0.2", "#178a85"), (.16, "0.1", "#dc9252")):
        ax.bar(np.arange(2) + offset, [r["mean_scores"][scale] for r in e4], width=.3, label=f"Residual scale {scale}", color=color)
    ax.set(xticks=[0, 1], xticklabels=["Dev-Fast", "Val-Fast"], ylabel="Điểm trung bình",
           title="E4: chỉ giảm biên độ residual | mỗi tập 5 × 2.016 bước, seed 42")
    ax.legend()
    finish(fig, "06_e4_scale.png")
    return paths


def environment():
    names = ["numpy", "numba", "pandas", "matplotlib", "gymnasium", "gin-config", "opencv-python", "protobuf",
             "pillow", "pytz", "holidays", "plotly", "seaborn", "scipy", "scikit-learn", "pyyaml",
             "absl-py", "importlib_resources", "imageio", "tqdm", "torch", "nbformat", "optuna"]
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    (ROOT / "team_hvac/requirements.txt").write_text(
        "# Versions observed in the verified local environment; Python 3.13, Windows.\n"
        "# Install the starter kit at the recorded commit separately (see README).\n"
        + "\n".join(f"{n}=={v}" for n, v in versions.items()) + "\n", encoding="utf-8")
    write(EVIDENCE / "environment.json", {"python": sys.version, "platform": platform.platform(), "packages": versions,
                                          "starter_kit_commit": "1fb75606d12e016463fbc63de704967c5b2bf9d5"})


def report(data, paths):
    sys.path.insert(0, str(ROOT / "output/build_deps"))
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether
    from xml.sax.saxutils import escape
    pdfmetrics.registerFont(TTFont("ArialVN", "C:/Windows/Fonts/arial.ttf"))
    pdfmetrics.registerFont(TTFont("ArialVNB", "C:/Windows/Fonts/arialbd.ttf"))
    pdfmetrics.registerFontFamily("ArialVN", normal="ArialVN", bold="ArialVNB", italic="ArialVN", boldItalic="ArialVNB")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="VN", fontName="ArialVN", fontSize=10, leading=15, spaceAfter=8))
    styles.add(ParagraphStyle(name="SmallVN", parent=styles["VN"], fontSize=8, leading=11))
    styles.add(ParagraphStyle(name="HeadVN", fontName="ArialVNB", fontSize=17, leading=22, textColor=colors.HexColor("#153654"), spaceAfter=14))
    styles.add(ParagraphStyle(name="SubVN", fontName="ArialVNB", fontSize=11, leading=15, spaceBefore=8, spaceAfter=7))
    styles.add(ParagraphStyle(name="TitleVN", parent=styles["HeadVN"], fontSize=26, leading=34, alignment=TA_CENTER))
    flow, html = [], []

    def p(text, style="VN"):
        flow.append(Paragraph(text, styles[style]))
        html.append(f"<p>{text}</p>")

    def h(text):
        flow.append(Paragraph(text, styles["HeadVN"]))
        html.append(f"<h1>{text}</h1>")

    def page():
        flow.append(PageBreak())

    def table(headers, rows, widths=None):
        cells = [[Paragraph(escape(str(v)), styles["SmallVN"]) for v in row] for row in [headers, *rows]]
        t = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([("BACKGROUND", (0,0),(-1,0),colors.HexColor("#e6eef5")),
                               ("VALIGN", (0,0),(-1,-1),"TOP"), ("BOTTOMPADDING",(0,0),(-1,-1),7),
                               ("TOPPADDING",(0,0),(-1,-1),7), ("LINEBELOW",(0,0),(-1,0),.7,colors.HexColor("#637f99")),
                               ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f7f9fb")])]))
        flow.extend([t, Spacer(1, 8)])
        html.append("<table>" + "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>" for row in [headers, *rows]) + "</table>")

    def fig(index, caption):
        from PIL import Image as PILImage
        with PILImage.open(paths[index]) as im:
            width, height = im.size
        flow.append(Image(str(paths[index]), width=172*mm, height=172*mm*height/width))
        p(caption, "SmallVN")
        html.append(f'<img src="figures/{paths[index].name}" alt="{caption}">')

    e4 = read("team_hvac/results/day11/decision.json")
    lock = read("team_hvac/results/day12/g5_lock.json")
    kaggle = read("team_hvac/results/day12/kaggle_status.json")
    vm = data["val"]["mean_scores"]
    hm = {k:r["mean_score"] for k,r in data["hold"]["scores"].items()}
    flow.append(Spacer(1, 24*mm))
    p("ĐIỀU KHIỂN HVAC<br/>PID CẢI TIẾN VÀ<br/>RESIDUAL PPO THEO PHÒNG", "TitleVN")
    p("Báo cáo tổng hợp thực nghiệm và bàn giao mốc ngày 14", "SubVN")
    p("Dự án Smart Buildings | Hoàng · Chiến · Châu")
    p("Ngày tổng hợp: 06/12/2026 (giờ Việt Nam). Các mốc ngày 1-14 là chặng công việc, không phải cam kết số ngày lịch hay giờ người đã thực hiện.")
    table(["Kết quả chính", "Giá trị"], [["PID nền cuối", "Precondition60PID"], ["Residual được chọn", "E2a, checkpoint 75, scale " + str(lock["selected_scale"])],
          ["Val-Full E2a / PID nền", f"{vm['75']:.6f} / {vm['pid_only']:.6f}"],
          ["Hold-out E2a / PID gốc", f"{hm['e2a']:.6f} / {hm['pid_water']:.6f}"],
          ["Kaggle Submission #3", "0,07085 - COMPLETE, ref 59343573"]], [85*mm, 87*mm])
    p("Minh bạch: Codex hỗ trợ triển khai mã, chạy thí nghiệm, kiểm toán số liệu và soạn báo cáo. Không quy đổi các lượt máy thành giờ lao động hay xác nhận các thành viên đã đọc, tự viết hoặc bảo vệ xong.", "SmallVN")
    page()

    h("1. Bài toán và câu hỏi nghiên cứu")
    p("Bộ điều khiển cần giữ nhiệt độ các phòng trong dải tiện nghi khi có người, đồng thời giảm tiền năng lượng và phát thải carbon. Mỗi bước mô phỏng dài 5 phút. Một lượt chấm đầy đủ gồm 8.640 bước, tương ứng 30 ngày.")
    p("Câu hỏi xuyên suốt là: PID gốc đang mất điểm ở đâu; các thay đổi lịch vận hành và luật vật lý giúp được bao nhiêu; khi đã có PID tốt hơn thì Residual PPO còn đóng góp thêm được gì?")
    p("Hệ thống trung tâm AHU điều khiển gió cấp, áp suất, gió hồi và bật/tắt. Từng phòng có VAV điều chỉnh cửa gió và van sưởi lại. AHU trong mô hình chỉ làm lạnh; sưởi do nước nóng qua VAV. Nhiệt độ gió xả VAV bị giới hạn ở 308,15 K (35 °C). Vì vậy giảm quạt có thể tiết kiệm điện nhưng cũng làm giảm công suất nhiệt truyền vào phòng.")
    p("<b>Thước đo.</b> r = 0,6 × normalized_productivity_regret - 0,2 × energy_cost - 0,2 × carbon_emission. Hạng regret trong code mang dấu phạt. Điểm = |trung bình reward|, càng thấp càng tốt. Không diễn giải mức giảm điểm thành mức tiết kiệm kWh hay tiền điện nếu chưa có đo riêng.")
    p("Phân rã tổn thất gồm tiện nghi khi có người (OccComfort), năng lượng và carbon khi có người (OccE+C), năng lượng và carbon khi vắng người (UnoccE+C). Phạt tiện nghi bằng 0 khi không có người, nhưng việc tắt thiết bị vẫn có thể làm tăng phạt khi người quay lại.")
    p("<b>E0 đo lại PID gốc.</b> Bảng dưới chia tổng từng thành phần cho 8.640 bước; đơn vị là điểm phạt chuẩn hóa mỗi bước. Đây là ba kịch bản Dev cụ thể, không phải trung bình toàn bộ Dev.")
    table(["Kịch bản PID gốc", "Tiện nghi", "Năng lượng", "Carbon", "Tổng điểm"],
          [[r["building"].replace("building_train_", "b")+"/"+r["weather"],
            *[f"{float(r[k])/8640:.5f}" for k in ("comfort_loss", "energy_loss", "carbon_loss")],
            f"{float(r['score_per_step']):.5f}"] for r in data["e0"] if r["policy"] == "pid_water"],
          [60*mm,28*mm,28*mm,28*mm,28*mm])
    p("<b>Phạm vi kết luận.</b> Báo cáo chính trình bày chuỗi PID - Residual PPO trong team_hvac. Nhánh physics trong temp có điểm Kaggle tốt hơn, được ghi riêng trong phụ lục; không dùng kết quả đó để gán công lao cải thiện cho E2a.")
    page()

    h("2. Phương pháp điều khiển")
    p("<b>PID cải tiến.</b> Precondition60PID đọc comfort_mode_now và comfort_mode_soon. Trong khoảng sắp vào giờ tiện nghi, nó tạm dùng dải tiện nghi thay cho dải eco rồi khôi phục cấu hình sau khi tính action. Cơ chế này chuẩn bị nhiệt sớm 60 phút, còn lại giữ logic PIDWaterResetPolicy gốc.")
    p("<b>Residual theo phòng.</b> Với mỗi phòng i: a_final,i = clip(a_PID,i + s × tanh(z_i), -1, 1). Hai kênh residual là damper và reheat. E2a không thay action bật/tắt hoặc các kênh AHU. Metadata quyết định đúng chỉ số cảm biến và action; kênh thiếu bị loại bằng mask.")
    p("Đầu vào E2a hiện chỉ có một đặc trưng nhiệt độ Kelvin mỗi phòng, sau đó chuẩn hóa (T - 295)/5. Encoder hai lớp 64 nút dùng chung cho tất cả phòng. Actor tạo Gaussian hai kênh; critic lấy trung bình biểu diễn phòng thật rồi dự báo giá trị cả tòa. Đổi thứ tự phòng làm đầu ra actor đổi tương ứng và giữ nguyên giá trị critic trong dung sai số học, phù hợp nguyên lý gộp tập hợp [3].")
    p("Trạng thái vật lý thật còn gồm nhiệt của kết cấu, nước, gió và lịch người. Policy chỉ quan sát một phần của trạng thái qua nhiệt độ tức thời, nên không chứng minh quan sát này có tính Markov. Số phòng N thay đổi giữa tòa; action residual có dạng N × 2, reward là một số chung cho cả tòa. Kiến trúc chia sẻ giúp đổi N mà không đổi số tham số mạng.")
    p("<b>PPO và GAE.</b> PPO tối ưu mục tiêu có clip với tỷ số xác suất policy mới/cũ [1]. Advantage dùng GAE [2], gamma 0,99 và lambda 0,95. Các lệnh sau tanh dùng hiệu chỉnh log mật độ để tránh tính sai xác suất. Truncation được bootstrap; episode kết thúc thật không bootstrap.")
    table(["Tham số", "Giá trị E2a"], [["Learning rate / optimizer", "3e-4 / Adam"], ["Clip / epoch / minibatch", "0,2 / 4 / 64"], ["Value / entropy coefficient", "0,5 / 0,001"], ["Gradient norm max", "0,5"], ["Train", "120 update × 64 bước × 5 kịch bản"], ["Seed / scale", "42 / 0,2"], ["Checkpoint cuối được chọn", "75 (không phải checkpoint cuối train)"]], [85*mm, 87*mm])
    page()

    h("3. Thiết kế thực nghiệm và tính so sánh")
    table(["Tập", "Tòa / số kịch bản", "Thời lượng / vai trò"], [["Dev", "1, 2 / 10", "Thiết kế luật và tune; có lượt 2.016 và 8.640 bước"], ["Dev-Fast", "1, 2 / 5", "Huấn luyện và sàng lọc E4"], ["Val-Fast", "7, 8 / 5", "2.016 bước; sàng lọc và chọn checkpoint"], ["Val-Full", "7, 8 / 10", "8.640 bước; quyết định mô hình"], ["Hold-out", "4, 5 / 10", "8.640 bước; đánh giá sau khóa G4"]], [30*mm, 51*mm, 91*mm])
    p("Các tập Dev, Val-Full và Hold-out không giao nhau theo tòa. Cùng một khí hậu có thể có ở nhiều tập. Val-Fast là tập con của Val-Full; việc chọn checkpoint bằng Val-Fast tạo thiên lệch chọn lựa, nên Val-Full chỉ là xác nhận dài ngày, không phải một tập hoàn toàn chưa được quan sát.")
    p("<b>Hai mốc PID gốc khác nhau.</b> Bảng ngày 5 dùng PID gốc Châu chạy lại: 0,059071 trên Val-Full. Tệp baseline_returns.json đi kèm starter kit có trung bình 0,055549 trên cùng danh sách nhưng không cùng lượt chạy. Bảng PPO chính chỉ so PID nền 0,050382 với E2a/E2c chạy cặp. Không trộn hai baseline gốc để tính một tỷ lệ cải thiện.")
    p("Hold-out của quy trình PID/PPO được chấm sau khi ghi khóa G4. Tuy nhiên toàn dự án có nhánh physics trước đó đã xem All-30. Vì vậy không khẳng định đội chưa từng biết bất kỳ thông tin nào từ hai tòa Hold-out; chỉ xác nhận quy trình khóa và chấm của chuỗi nghiên cứu này.")
    p("Các kết quả PPO cuối dùng seed 42. Chưa có đánh giá nhiều seed hoặc khoảng tin cậy cho chênh lệch nhỏ 2-3%. Không có lượt Pure PPO trong hồ sơ để hoàn thành dòng ablation đó; báo cáo không tự tạo số cho một phép thử chưa chạy.")
    page()

    h("4. Kết quả cải tiến PID (E0-E1d)")
    table(["Biến thể", "Val-Full", "Đổi so PID gốc", "Thắng /10"], [[r["policy"], f"{float(r['val_full_lb']):.6f}", f"{float(r['delta_vs_pid_water_pct']):+.2f}%", r["wins_vs_pid_water"]] for r in data["pid"] if r["policy"] != "v8_base"], [65*mm, 33*mm, 44*mm, 30*mm])
    fig(0, "Hình 1. Bộ chấm của Châu, 10 kịch bản Val-Full × 8.640 bước; nguồn: day5/output/val_full.")
    p("Precondition60 giảm 14,709% so với PID gốc cùng lô, thắng 7/10, kịch bản thua nhiều nhất 1,784%. Ngưỡng G2 đề ra 15%; nhóm ghi nhận ngoại lệ thay vì coi như tự động đạt ngưỡng. Optuna tốt hơn 19% trên Dev dài ngày nhưng kém 5,159% trên Val. Shutdown tiết kiệm ngoài giờ nhưng có thể gây lạnh sâu hoặc dao động khi bật lại.")
    page()

    h("5. Residual PPO và phép so .sum / .mean")
    p("Với các kênh Gaussian độc lập có điều kiện, tổng chênh lệch log xác suất cho log tỷ số xác suất chung. Nếu chia tổng đó cho số kênh d rồi lấy exp, tỷ số thành r^(1/d). Dùng cùng clip [0,8; 1,2] khi ấy tương ứng với khoảng [0,8^d; 1,2^d] trên tỷ số chung. Do đó clip_fraction của hai mục tiêu không thể so trực tiếp nếu không ghi joint_clip_fraction.")
    fig(1, "Hình 2. Điểm Val-Fast theo checkpoint; checkpoint 0 là actor suy luận residual bằng 0.")
    p("E2a .sum/0,2 tốt nhất ở update 75: 0,046939 so với PID 0,053445, giảm 12,17%. Update 120 đạt 0,053563, kém PID 0,22%. Hai lượt .mean có checkpoint đã train tốt nhất là 0,088432 và 0,083691, đều kém PID. Kết luận chỉ áp dụng cho cấu hình và ngân sách đã thử, không chứng minh mọi dạng chuẩn hóa đều kém.")
    stats = data["comparison"]["runs"]["E2a .sum/0.2"]["train_metrics_mean"]
    table(["Chỉ số P5 của E2a", "Trung bình trong train"], [["Dịch chuyển trọng số L2", f"{stats['param_delta_norm']:.5f}"],
          ["Clip fraction", f"{100*stats['clip_fraction']:.2f}%"], ["KL xấp xỉ", f"{stats['approx_kl']:.5f}"],
          ["Hiệu chỉnh bị biên chặn hoàn toàn", f"{100*stats['saturation_masked_frac']:.2f}%"],
          ["Mức đổi action thực tế", f"{stats['effective_action_diff']:.5f}"]], [112*mm,60*mm])
    page()
    h("5.1. Chẩn đoán hành vi học và biên thiết bị")
    fig(2, "Hình 3. Chỉ số trung bình trong train; không phải một phép can thiệp nhân quả độc lập.")
    p("E2a có 13 update với clip_fraction trên 40%, nhưng dịch chuyển trọng số ở nhóm đó vẫn từ 0,0457 đến 0,5876. Vì vậy chưa có bằng chứng mạng đứng yên do clip. Khoảng 36,85% yêu cầu hiệu chỉnh bị chặn hoàn toàn ở biên, song mức đổi action thực tế trung bình vẫn 0,03494: bão hòa chỉ giải thích một phần giới hạn.")
    p("Hai nhánh .mean có mức đổi action thực tế 0,15553 và 0,19022, lớn hơn E2a, trong khi Validation xấu đi. Joint clip trung bình tương ứng 93,09% và 90,20%, dù clip trên tỷ số đã chuẩn hóa thấp hơn nhiều. Kết quả phù hợp với trường hợp mạng học và can thiệp nhưng can thiệp không có lợi trong cấu hình đã thử.")
    table(["Giả thuyết P5", "Cách kiểm tra", "Kết luận từ các lượt này"],
          [["5A: trọng số không đổi", "Dịch chuyển tham số, clip và KL", "Chưa thấy trọng số đứng yên ở E2a."],
           ["5B: residual bị biên chặn", "Tỷ lệ bị chặn và action sau clip", "Có ảnh hưởng đáng kể, nhưng không chặn hết."],
           ["5C: sửa lệnh gây hại", "Action thực đổi cùng điểm Val xấu", "Phù hợp nhất với hai nhánh .mean."]], [45*mm,58*mm,69*mm])
    page()

    h("6. Val-Full, Hold-out và Public LB")
    table(["Mô hình", "Val-Full", "Hold-out", "Kaggle public"], [["PID gốc", "0,059071 (lô Châu)", f"{hm['pid_water']:.6f}", "0,07414"], ["Precondition60", f"{vm['pid_only']:.6f}", f"{hm['pid_best']:.6f}", "0,07231"], ["Precondition60 + E2a", f"{vm['75']:.6f}", f"{hm['e2a']:.6f}", "0,07085"], ["Precondition60 + E2c", f"{data['c']['mean_score']:.6f}", "Không chọn/chưa chấm", "Không nộp"]], [52*mm, 43*mm, 38*mm, 39*mm])
    p("E2a giảm 3,44% so với PID nền trên Val-Full, thắng 4/10 kịch bản. Trên Hold-out, PID cải tiến giảm 9,27% so với PID gốc; thêm PPO giảm tiếp 2,02%, tổng cộng giảm 11,10%. Submission #3 ref 59343573 được API Kaggle xác nhận COMPLETE với điểm 0,07085; giảm 2,02% so với Submission #2. Điểm E2a không đạt mốc Top 150 hiện tại (0,00943). Nhánh riêng của đội đã đạt hạng 93 với 0,00922, không phải điểm E2a.")
    fig(3, "Hình 4. Trung bình hai tòa trong mỗi khí hậu, seed 42; nguồn: các lượt chấm cặp ngày 8-9.")
    page()

    h("7. Khả năng tổng quát hóa và các ca mất điểm")
    fig(4, "Hình 5. Ba mốc chấm cùng 10 kịch bản Hold-out × 8.640 bước, seed 42.")
    table(["Tập", "Kịch bản tệ nhất E2a", "Điểm"], [[r["split"], r["scenario"].replace("building_train_", "b"), f"{r['score']:.6f}"] for r in data["worst"][:5]], [32*mm, 105*mm, 35*mm])
    p("Fairbanks có các phòng thiếu nhiệt khi AHU tắt và một số phòng lớn chạm giới hạn gió xả 35 °C. Ở Phoenix, các log ngày 3 ghi nhận reheat mở khi phòng đã nóng và dao động giữa thiếu/thừa nhiệt. E2a chỉ nhìn nhiệt độ hiện tại nên không biết trạng thái gió cấp, chi phí theo giờ, quán tính tường hay lịch người. Đây là các giới hạn đầu vào quan trọng.")
    p("Replay ngày 7 cho thấy có lệnh tăng reheat lúc AHU tắt; các ca đó cho biết trạng thái hệ và hướng lệnh ở từng bước, chưa chứng minh tác động nhân quả lên reward. E2c đã thử thêm quyền sửa AHU nhưng không cải thiện đủ; dừng ở update 80 theo G3, giữ checkpoint 25 để so sánh.")
    page()

    h("8. Ngày 11: một thí nghiệm tinh chỉnh cuối")
    p("E4 giữ nguyên actor checkpoint 75, PID, seed và tập dữ liệu; chỉ giảm scale residual khi suy luận từ 0,2 xuống 0,1. Giả thuyết là giảm mức can thiệp có thể hạn chế các hiệu chỉnh gây hại. Protocol được lưu trước khi nhận kết quả: cả Dev-Fast và Val-Fast phải giảm điểm ít nhất 1% mới chấm Val-Full; chỉ nhận nếu Val-Full giảm ít nhất 1% và không kịch bản nào thua quá 3%. Không mở thêm tìm kiếm scale.")
    fig(5, "Hình 6. Thử nghiệm E4 đã đăng ký trước; nguồn: team_hvac/results/day11/protocol.json và các tệp điểm.")
    table(["Thước đo", "Kết quả"], [["Đổi điểm Dev-Fast", f"{e4['dev_change_pct']:+.3f}%"], ["Đổi điểm Val-Fast", f"{e4['val_fast_change_pct']:+.3f}%"], ["Quyết định", e4["status"]], ["Scale giữ cuối", str(lock["selected_scale"])]], [85*mm, 87*mm])
    p("Một kết quả âm vẫn có ích: nó giới hạn giả thuyết cần theo đuổi và tránh sửa thuật toán sau khi đã xem Hold-out. Không tuyên bố đã tự đọc các notebook công khai hay thử thêm ý tưởng nếu không có bằng chứng. Tài liệu nghiên cứu sử dụng là PPO, GAE và Deep Sets trong danh mục tham khảo.")
    page()

    h("9. Đóng gói, khóa mã và tái lập")
    p("Final_Submission.ipynb chứa PID, actor NumPy và metadata cần cho suy luận; không cần PyTorch khi chấm notebook. CPU, Internet OFF, gắn dữ liệu cuộc thi. Actor ban đầu khớp PyTorch với sai số tối đa 4,47e-8. Bản notebook ngày 9 khớp action simulator với sai số tối đa 0; P95 gồm PID đạt 0,734 ms trong lượt đã lưu. Biên bản ngày 13 ghi riêng phép kiểm tra lại của bản cuối.")
    p("Khóa G5 ghi SHA-256 của actor, thuật toán và notebook; mã thuật toán trong starter-kit giữ nguyên. Mã cũ được giữ để truy nguồn thay vì xóa lịch sử. Gói code.zip chỉ lấy nguồn, kết quả nhẹ, cấu hình và dữ liệu chứng minh cần thiết; không kèm venv, cache, token, tài khoản Kaggle hoặc bản sao dữ liệu simulator.")
    p("Kiểm tra tái lập tạo một cây mã riêng, sao chép simulator và dữ liệu, nhập module từ cây đó và chạy unit tests, smoke evaluation, đối chiếu notebook. Dùng cùng Python và phụ thuộc đã cài. Đây là kiểm tra tách mã, không phải xác nhận cài mới trên máy khác hay một người thứ hai đã tự chạy.")
    p("Môi trường đã quan sát: Python 3.13 trên Windows; NumPy 2.2.6, Numba 0.61.2, PyTorch 2.15.0+cpu. Các phiên bản này khác một số pin trong pyproject của BTC; requirements.txt ghi đúng môi trường local đã kiểm chứng. Commit starter-kit: 1fb75606d12e016463fbc63de704967c5b2bf9d5.")
    p("Lệnh tái lập chi tiết ở team_hvac/README.md. Các tệp number_audit.json, clean_repro.json và notebook_verification.json là bằng chứng máy đọc được. Chưa kiểm chứng cài mới các phụ thuộc trên một hệ điều hành khác.")
    table(["Lỗi/điểm dễ nhầm thực tế", "Cách xử lý đã ghi nhận"], [["Sai thứ tự phòng và kênh VAV", "Đọc metadata, mask kênh thiếu; test hoán vị và residual bằng 0."],
          ["Lẫn số chuẩn hóa và Kelvin", "Giải chuẩn hóa theo metadata; đối chiếu với PID gốc."],
          ["Log nhiệt độ lệch một bước", "Nhánh Chiến ghi trước bước; Châu dịch chuỗi để đối chiếu."],
          ["Nhầm clip của .mean với clip chung", "Ghi joint_clip_fraction và joint_approx_kl bên cạnh objective."],
          ["Notebook thiếu tên kernel", "Bổ sung kernelspec python3 rồi chạy lại trên Kaggle."],
          ["Gateway local thiếu proto_compiler", "Đối chiếu action simulator local và xác nhận chạy offline trên Kaggle."],
          ["Script đóng gói import prototype", "Bỏ import residual_hvac; hằng số đường dẫn/competition nằm trong module nhóm, kiểm tra lại ở bản sao."]], [70*mm,102*mm])
    page()

    h("10. Kết luận, giới hạn và ghi nhận đóng góp")
    p("Trong chuỗi nghiên cứu này, cải tiến PID có lợi nhất là chuẩn bị nhiệt sớm; thêm residual từng phòng tạo lợi ích nhỏ nhưng giữ được trên Val-Full, Hold-out và Public LB. Đổi objective sang .mean hoặc tăng quyền sửa AHU không thắng cấu hình E2a đã chọn. Chọn checkpoint và đánh giá đủ 30 ngày là cần thiết: kết quả 7 ngày đã phóng đại lợi ích và có thể đảo thứ tự mô hình.")
    p("Các giới hạn gồm một seed, đầu vào RL chỉ có nhiệt độ, train trên 5 kịch bản và một đoạn thời gian liên tục, chưa có Pure PPO và chưa kiểm chứng cài mới trên máy khác. Chuỗi E2a không đạt điểm Top 150; mục tiêu hạng của toàn đội đạt bằng nhánh riêng. Không suy ra RL luôn tốt hơn luật vật lý: nhánh physics riêng đã có điểm Kaggle thấp hơn nhiều.")
    table(["Phần việc", "Ghi nhận theo hồ sơ"], [["Hoàng", "Quyết định hướng triển khai, khóa cấu hình và notebook; làm việc với nhánh RL và Kaggle theo nhật ký."], ["Chiến", "Các biến thể PID E1a-E1d, lệnh chạy, Optuna và dữ liệu Dev được bàn giao qua nhánh chien."], ["Châu", "Bộ chấm, phân rã, chia tập, phân tích ca lỗi, bảng PID Val-Full và đồ thị theo thư mục day3-day5."], ["Codex", "Hỗ trợ triển khai RL/wrapper/test, đóng gói và chạy; trong phiên ngày 11-14 chạy E4, kiểm toán, tạo báo cáo và gói bàn giao."]], [30*mm, 142*mm])
    p("Không có sổ giờ người đã xác minh để điền số giờ thực tế cho từng thành viên. Các con số 6 giờ/ngày trong kế hoạch là ngân sách, không phải công việc đã được đo. Nhóm cần tự đọc, chỉnh sửa phần nhận định của mình và luyện bảo vệ; tác vụ máy không xác nhận thay được việc đó.")
    p("Hướng phát triển có cơ sở: bổ sung trạng thái AHU/gió cấp và xu hướng nhiệt; phân biệt giới hạn phần cứng với lỗi bật/tắt; nhiều seed; kiểm tra đối lưu/lịch người mới. Các hướng này là đề xuất, không phải thí nghiệm đã hoàn tất trong bản khóa.")
    page()

    h("11. Tham khảo và nguồn số liệu")
    for text in ["[1] Schulman và cộng sự (2017). Proximal Policy Optimization Algorithms. https://arxiv.org/abs/1707.06347",
                 "[2] Schulman và cộng sự. High-Dimensional Continuous Control Using Generalized Advantage Estimation. https://arxiv.org/abs/1506.02438",
                 "[3] Zaheer và cộng sự. Deep Sets. https://arxiv.org/abs/1703.06114",
                 "[4] Smart Buildings starter kit, commit 1fb7560. https://github.com/smart-buildings-2026/starter-kit",
                 "[5] Nhật ký nhóm: team_hvac/docs/nhat_ky.md; báo cáo PID: day3/output/reports, day4/output/reports, day5/output/reports.",
                 "[6] Val-Full: team_hvac/results/day8/e2a_val_full/scores.json và day8/e2c/val_full.json. Hold-out: day10/holdout_comparison.json.",
                 "[7] E4: team_hvac/results/day11/protocol.json, dev_fast.json, val_fast.json, decision.json. Mọi bảng dùng cùng tập và thời lượng ghi trong tệp.",
                 "[8] Kaggle API: team_hvac/results/day12/kaggle_status.json. Notebook ngày 10: https://www.kaggle.com/code/truonghoangeee/day-10-smart-buildings"]:
        p(text, "SmallVN")
    h("Phụ lục: nhánh physics riêng")
    p("API Kaggle xác nhận một bài nộp khác ref 59368067 đạt 0,00922; các bài physics/PPO mới hơn có trạng thái PENDING ở lần kiểm tra. Bảng xếp hạng công khai tải lúc 19:08 ngày 06/12/2026 (giờ Việt Nam) ghi đội INT3405E2-HackaThree, TeamId 17403658, ở hạng 93/804 đội; hạng 150 có điểm 0,00943. Do đó mục tiêu Top 150 của toàn đội đã đạt tại ảnh chụp dữ liệu này.")
    p("Chưa ánh xạ chắc ref 59368067 tới SHA-256 notebook trong phiên này, nên không tự gọi nó là E2a hoặc dùng nó thay số 0,07085 của Submission #3. Mã và kết quả trong temp không bị sửa hoặc đưa vào gói nghiên cứu PID/PPO. Nguồn bảng xếp hạng và mã băm nằm trong results/day12/leaderboard.json.")
    p("Khi chọn bài thi cuối cần dùng đúng notebook/version và bằng chứng provenance, đồng thời giữ nguyên ghi nhận nguồn AI và việc nhánh physics đã xem All-30. Không có bằng chứng thao tác select hai bài Private LB trong hồ sơ nên không đánh dấu thao tác đó đã hoàn thành.")
    p("Tệp kiểm toán liệt kê SHA-256 nguồn dữ liệu để các số trong báo cáo truy ngược được. Report.html là bản nội dung có thể mở và sửa; Report.pdf là bản dàn trang để đọc/in.")

    def footer(canvas, doc):
        canvas.setFont("ArialVN", 8)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(19*mm, 12*mm, "Smart Buildings | PID + Residual PPO | 06/12/2026")
        canvas.drawRightString(191*mm, 12*mm, str(doc.page))
    SimpleDocTemplate(str(OUT / "Report.pdf"), pagesize=(210*mm,297*mm), rightMargin=19*mm,
                      leftMargin=19*mm, topMargin=18*mm, bottomMargin=21*mm,
                      title="Smart Buildings - PID cải tiến và Residual PPO", author="Nhóm HVAC; Codex hỗ trợ tổng hợp").build(flow,onFirstPage=footer,onLaterPages=footer)
    (OUT / "Report.html").write_text('<!doctype html><html lang="vi"><meta charset="utf-8"><title>Báo cáo HVAC</title>'
        '<style>body{font:16px/1.65 Arial,sans-serif;max-width:980px;margin:40px auto;color:#17324d}table{border-collapse:collapse;width:100%;font-size:14px}td{padding:10px;border-bottom:1px solid #ddd}tr:first-child{background:#e6eef5;font-weight:bold}img{width:100%}h1{margin-top:44px}</style>' + "\n".join(html) + '</html>', encoding="utf-8")


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    for required in ("team_hvac/results/day11/decision.json", "team_hvac/results/day12/g5_lock.json",
                     "team_hvac/results/day12/kaggle_status.json", "team_hvac/results/day13/clean_repro.json"):
        if not (ROOT / required).exists():
            raise FileNotFoundError(f"Complete the prerequisite before rendering: {required}")
    OUT.mkdir(parents=True, exist_ok=True)
    data = evidence()
    environment()
    paths = figures(data)
    report(data, paths)
    print(json.dumps({"report": str(OUT / "Report.pdf"), "figures": len(paths), "audit": data["audit"]["status"]}))


if __name__ == "__main__":
    main()
