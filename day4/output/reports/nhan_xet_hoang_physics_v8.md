# Nhận xét notebook `truonghoangeee/t-i-u-v-t-l` ("tối ưu vật lý", Physics-Optimal v8) — Châu, 02/12

*Chỉ đọc code (khoảng 1.500 dòng), log Kaggle, lịch sử nộp bài, và metadata simulator. Chưa chấm lại bằng bộ chấm nội bộ (cần nhóm đồng ý chạy).*

## 1. Notebook là gì
- Bộ điều khiển dựa trên mô hình vật lý, viết tay, **không dùng RL và không dựa trên `pid_water`**. Gồm các thành phần:
  - **Mô hình nhiệt online cho từng phòng:**
    - nhiệt dung `G_cap` khởi tạo từ diện tích sàn lấy trong `zone_map`, cập nhật kiểu Kalman 1/N;
    - drift (độ trôi nhiệt độ) tính riêng khi AHU tắt và khi AHU bật;
    - hiệu chỉnh bias (Luenberger), dự báo trước 1 bước.
  - **Chọn SAT và tỉ lệ hồi gió (recirc) cho từng AHU** bằng cách thử khoảng 10–15 ứng viên. Mỗi ứng viên được tính chi phí theo **đúng đơn vị reward của simulator**: giá điện theo giờ (TOU), carbon theo giờ, gas, comfort.
  - **Biên an toàn riêng cho từng phòng kiểu Newsvendor:** biên = hằng số + k × sai số dự báo EMA (trung bình trượt mũ), cộng thêm phần đệm buổi sáng.
  - **MPC 3 bước "bật ngay hay chờ 5 phút"** cho AHU, chỉ chạy khi mọi phòng đang an toàn.
  - **Các phần khác:**
    - pre-conditioning theo "đường cong Pontryagin" (đường nhiệt độ đích lùi dần tới giờ mở cửa);
    - tự đặt nhiệt độ nước nóng theo nhu cầu;
    - phát hiện ngày lễ;
    - tắt sớm buổi tối khi không còn người;
    - giải mã chính xác số người.
- Wrapper nộp bài an toàn: `nan_to_num`, clip action, ép kiểu float32/int32.

## 2. Kết quả (đối chiếu được)
| Nguồn | `pid_water` | v8 | Ghi chú |
|---|---|---|---|
| **Public LB Kaggle** | 0,07414 | **0,00977** (nộp 29/11 08:05, khớp thời điểm output của notebook) | **tốt hơn 7,6 lần** |
| Gateway Kaggle, `b1/atlanta_2` (8.641 bước) | −0,0246 | **−0,0028** | 8,8 lần |
| Local, theo header notebook | Dev 0,0760* · Val 0,0591* | Dev 0,00971 · Val 0,00717 · All-30 0,00685 | *số `pid_water` lấy từ bộ chấm của Châu |

- **Kiểm tra chéo:** với cả hai policy, Public LB ≈ Dev local (`pid_water` 0,0741 so với 0,0760; v8 0,00977 so với 0,00971).
  - → Điểm Dev của v8 trong header **đáng tin**.
  - → **Dev là thước đo dự báo Public LB tốt** (Val-Full "dễ" hơn khoảng 20%, cả hai policy đều vậy).
- Thời gian chạy trên Kaggle: 829 giây cho 8.641 bước (`pid_water` 725 giây), không có vấn đề.

## 3. Rủi ro và lỗi cần sửa
1. **Hold-out đã bị "nhìn" nhiều lần.**
   - Header báo điểm b4/b5 cho từng phiên bản ("Locked Hold-out −6,02%", "30/30 win rate" so với v7, v6b).
   - Hold-out đã được dùng để so phiên bản → **không còn là tập kiểm tra độc lập**. Điều này trái quy tắc kế hoạch: khóa tới Ngày 10, chấm 1 lần.
   - Bảng `BEST_PARAMS` ghi "tuned strictly on DEV", nhưng các công tắc `use_smart_precond=False` và `use_min_tw_boiler=False` có lẽ được chọn sau khi xem All-30.
   - → Đề xuất:
     - ngừng báo điểm b4/b5 từ giờ;
     - coi Public LB (số lần nộp có hạn) là thước đo độc lập còn lại;
     - mọi lựa chọn từ nay chỉ dựa trên Dev, xác nhận bằng Val.
2. **Chép cứng thông số simulator.** Các giá trị chép cứng gồm:
   - bảng giá điện TOU và carbon theo giờ, giá gas;
   - 80 kW điện / 205 kW gas mỗi AHU, trần xả 35°C, recirc tối đa 0,7, bồn nước 1,5 m³;
   - công thức đổi `oat = v·10 + 295` và `hws = v·20 + 330`.

   Châu đã kiểm tra: **khớp toàn bộ 30 kịch bản train**.
   - Trọng số 0,6/0,2/0,2 và `max_*_rate = n_AHU × 80/205 kW` đúng với tòa 3, 4, 6, 8, 9 AHU.
   - Metadata chuẩn hóa OAT đúng là trung bình 295, độ lệch chuẩn 10. HWS và lưu lượng VAV là giá trị thô.

   → **Hiện không sai.** Nhưng nếu tập test ẩn đổi cấu hình thì sẽ hỏng âm thầm.
   - → Nên đọc từ `observation_normalization_metadata` (policy đã có) thay cho công thức đoán.
   - → Nên thêm `assert` hoặc fallback khi metadata khác với giả định.
3. **Có hơn 100 tham số "magic"**, tuned trên 10 kịch bản Dev, nên dễ quá khớp.
   - Ví dụ: `0.015/n_zones` soft margin, `0.002` track_pen, `0.08` ngoài giờ, `2500 W`/`0.35 K` ngưỡng cập nhật `G_cap`, `12.0 *` tốc độ gia nhiệt.
   - Chưa có bằng chứng độ bền: đổi seed người và đối lưu, hoặc LOSO (leave-one-scenario-out) theo tòa.
4. **Không có bảng ablation độc lập.** Header chỉ ghi Δ tổng của v8 so với v7. 5 công tắc chưa có dòng số liệu riêng trên Val-Full, trong khi DoD Ngày 4 yêu cầu mỗi luật phải có dòng chứng minh riêng.
5. **Tái lập:**
   - Code chỉ nằm trong notebook (docstring ghi "Lives exclusively inside temp/").
   - Chưa có trong repo nhóm, chưa có test.
   - Nên đưa vào `team_hvac/controllers/physics_v8.py`, kèm `controller_sha256` và bảng điểm từng phiên bản.

## 4. Có thể cải thiện gì
| # | Hướng | Lý do / bằng chứng | Ai |
|---|---|---|---|
| 1 | **Phân rã tổn thất của v8** theo comfort / OccE+C / UnoccE+C × khí hậu × giờ, chạy trên Dev | Biết 0,0097 còn lại nằm ở đâu thì mới chọn được đòn bẩy tiếp theo. Với `pid_water`, comfort chiếm phần lớn; v8 có lẽ đã chuyển sang năng lượng chiếm phần lớn | Châu (bộ chấm sẵn có) |
| 2 | **Ablation 5 công tắc** trên Val-Full 8640, mỗi lần tắt 1 công tắc | Đáp ứng DoD và cho biết thành phần nào thật sự có ích | Châu |
| 3 | **Kiểm tra độ bền**: đổi seed (3 kịch bản Dev × 3 seed, đã có sẵn khung), LOSO theo tòa cho các tham số chính | Hơn 100 tham số trên 10 kịch bản | Châu + Chiến |
| 4 | **Bỏ chép cứng**: đọc chuẩn hóa từ metadata, `assert` cấu hình reward | Phòng trường hợp test ẩn khác | Hoàng |
| 5 | **Fairbanks và tòa lạnh**: chẩn đoán VAV Ngày 3 cho thấy `room_26`/`room_49` chạm trần 35°C vẫn thiếu nhiệt. Cần xem v8 xử lý bằng gì: pre-heat sớm hơn, giữ nhiệt ban đêm cho riêng phòng lớn | Giới hạn phần cứng, luật chung không giải được | Chiến |
| 6 | **MPC dài hơn hoặc chọn nhiều ứng viên hơn** (H 3 → 6–12 bước, tối ưu chung SAT, áp suất và nhiệt độ nước) | Hiện MPC chỉ dùng cho bật/chờ; SAT chọn theo lưới thô | Hoàng/Chiến |
| 7 | **Residual RL trên nền v8** thay vì trên `pid_water` | Xem mục 5 | Hoàng |

## 5. Hệ quả với kế hoạch 14 ngày (cần họp nhóm)
- Kế hoạch đang lấy **`pid_water` (0,074) làm nền**: E1a–E1d, `PID_rule_v1`, Optuna, Residual RL trên PID.
  - v8 đã ở mức **0,0098**. Mọi cải thiện kiểu E1a (−12% so với `pid_water`) vẫn tệ hơn v8 khoảng 6 lần.
  - → Bảng Ablation so với `pid_water` gần như hết ý nghĩa cho việc chọn bài nộp.
- Đề xuất:
  - **(a)** Đổi tham chiếu của bảng Ablation thành **v8 (đã đóng băng)**.
  - **(b)** E1b/E1c của Chiến nên thử dưới dạng **thay đổi trên v8**, hoặc dừng lại nếu v8 đã có sẵn (pre-conditioning, tắt ngoài giờ, khóa reheat khi nóng đều đã có).
  - **(c)** Residual RL học phần dư trên v8. Nhưng phần dư còn lại nhỏ (0,0098), nên cần ước lượng trần lợi ích trước khi đầu tư.
- **Việc của Hoàng cần làm rõ:**
  - 3 bài nộp 0,0098–0,0116 là v6b/v7/v8 phải không;
  - bài **đang PENDING** từ 07:47 hôm nay là phiên bản nào;
  - các số hold-out trong header được chạy bao nhiêu lần.
