# Ngày 3 — Châu cần gì từ Chiến để chấm E1a

*30/11/2026 · Châu chấm độc lập trên Val-Fast/Val-Full, vẽ Critical Points bộ 1 trên Dev*

> **Cập nhật 30/11:** Đã nhận `Train_Log_E1A.zip` (log Dev). Log khớp tuyệt đối bộ chấm của Châu. **Vẫn thiếu code policy** → chưa chấm được trên Val. Kết quả phân tích log: `ket_qua_day3.md`.

## 1. File cần gửi

| File | Nội dung |
|---|---|
| `rule_pid.py` | Class policy E1a (VD `RulePIDController`), **1 file tự chứa**, chỉ import `numpy` + `smart_buildings.*` |
| `e1a_<tên>.json` | Mỗi biến thể 1 file tham số, VD `e1a_baseline.json`, `e1a_sensor_band.json`, `e1a_eco_worst.json`, `e1a_eco_quantile.json`, `e1a_noeco_worst.json`, `e1a_noeco_quantile.json` |
| Bảng ngắn (trong tin nhắn là được) | Tên biến thể → thay đổi gì so với `pid_water`; kết quả Dev của Chiến (LB từng kịch bản, số bước) |
| Kết quả M3 (`b1/fairbanks_1`) | Hạ áp suất quạt có chạm trần 308,15 K không → giữ/bỏ luật quạt mùa đông |

## 2. Giao diện bắt buộc (giống BTC)

```python
class RulePIDController(PIDWaterResetPolicy):          # hoặc class riêng
    def __init__(self, building_meta_data, action_spec, **params):
        super().__init__(building_meta_data, action_spec)
        self.use_sensor_band = params.get("use_sensor_band", False)
        ...
    def get_action(self, observation) -> dict:          # {"continuous_action": ..., "discrete_action": ...}
        ...
```

- Mọi công tắc / tham số đọc từ `**params` (không sửa code giữa các biến thể) → JSON mặc định `{}` phải tái hiện y hệt `pid_water`.
- Không đọc file ngoài, không dùng thông tin tên tòa / tên kịch bản / thời tiết tương lai (giống điều kiện chấm trên Kaggle).
- Không ngẫu nhiên; nếu có thì cố định seed.

## 3. Châu sẽ chạy

```bash
python day3_ablation.py --name E1a_sensor_band --policy-file rule_pid.py \
       --class RulePIDController --params e1a_sensor_band.json --split val_fast   # 2016 bước, sàng lọc
python day3_ablation.py --name E1a_sensor_band ... --split val_full                # 8640 bước, quyết định
python day3_ablation.py --name E1a_sensor_band ... --split dev --only building_train_2/phoenix_6 \
       building_train_2/singapore_1 building_train_2/fairbanks_2 --steps 8640 --save-zones
python day3_critical_points.py --policies pid_water fixed_setpoint E1a_sensor_band ...
```

Chiến cũng tự chạy được bằng `--split dev` (2 file script trong `code/`).

## 4. Luật quyết định (đề xuất, chờ nhóm chốt)

| Điều kiện | Kết luận |
|---|---|
| Val-Fast 2016: LB tệ hơn `pid_water` > 20% | **Bỏ** ngay |
| Điện quạt (`blower_kwh`) > +10% so với `pid_water` | **Cảnh báo "nổ quạt"** (DoD Ngày 3) |
| Val-Fast tốt hơn | Ứng viên → **bắt buộc xác nhận Val-Full 8640** (7 ngày từng chọn sai policy tốt nhất, insight D2) |
| Val-Full 8640: LB TB tốt hơn `pid_water` (0,0591) | **Giữ**, ghi 1 dòng bảng Ablation |

Chênh < ~3% coi là nhiễu (insight D3: đổi seed lệch 0,4–2,4%).

## 5. Lưu ý từ Critical Points bộ 1 (Dev, tòa 2, 85 phòng) — gợi ý cho E1a

- **Phoenix:** cùng lúc có phòng nóng ~30°C và phòng lạnh 15–21°C khi có người (chênh nóng–lạnh TB 8,3 K với `pid_water`); AHU đổi trạng thái ở ~80% số bước có người với cả 3 baseline. Worst-Zone theo phòng nóng nhất có thể làm phòng lạnh lạnh thêm → nên xem cả 2 đầu.
- **Fairbanks:** 4 phòng (`room_9`, `room_26`, `room_49`, `room_19`) lạnh kinh niên 12–16°C với **cả 3 baseline** (chiếm ~20% độ lệch của cả tòa); `room_22` nóng ~27,7°C liên tục. Không phụ thuộc policy → có thể là giới hạn phần cứng (reheat bão hòa / trần 308,15 K) → liên quan trực tiếp M3.
- **Singapore:** `pid_water` đã tốt (lệch TB 0,39 K, không phòng nào lệch TB > 1 K) → dư địa nhỏ, cẩn thận làm tệ đi.

## 6. Cập nhật chẩn đoán VAV (30/11, chi tiết `ket_qua_day3.md` mục 2b)
- **Fairbanks:** phòng lạnh kinh niên chủ yếu do **AHU tắt** (43–46% độ lệch), không phải trần 308,15 K. Chỉ `room_26` và `room_49` (2 phòng lớn nhất) chạm trần 35°C vẫn thiếu nhiệt. → Gợi ý luật E1b/E1c: **không tắt AHU khi có phòng lệch lạnh > 1 K và có người**. Với M3: hạ áp suất quạt sẽ làm 2 phòng lớn càng thiếu nhiệt.
- **Phoenix:** 0% giới hạn phần cứng. Phòng tệ nhất dao động lạnh ↔ nóng, reheat còn mở khi phòng nóng (25–53% độ lệch). → **Khóa reheat khi phòng ≥ điểm giữa dải + deadband** (E1c), thay vì Worst-Zone.
