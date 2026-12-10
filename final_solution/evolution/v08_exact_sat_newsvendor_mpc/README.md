# v08 — Khởi tạo `G_cap` từ `zone_map`, Giải tích lưới SAT/Recirc, Newsvendor Margin & MPC 3 bước

- **Mã nguồn:** [controller_v8.py](controller_v8.py)
- **4 nâng cấp nguyên lý đệ nhất (all toggleable):**
  1. **`use_geom_gcap`:** Đếm thành phần liên thông 4-hướng từ `building_meta_data["zone_map"]` để tính diện tích sàn $A_i\ (\text{m}^2)$ (tương quan $r = 0.975$ với `G_cap` hội tụ), khởi tạo ngay ở Bước 0 + bộ lọc Kalman `1/N` → xóa sạch dao động sáng thứ Hai ngày đầu.
  2. **`use_exact_mixed_sat`:** Đánh giá lưới `(SAT, recirc)` theo chi phí USD + Carbon thực tế từng giờ (`_choose_sat_and_recirc_exact()`), tính đúng nhiệt độ gió trộn và công suất chiller/quạt.
  3. **`use_newsvendor_margin`:** Co giãn biên an toàn `margin_lo / margin_hi` theo độ bất định dự báo `k_sigma * sigma_pred` (bài toán Newsvendor tối ưu bất đối xứng giữa phạt bậc hai tiện nghi và tiết kiệm năng lượng).
  4. **`use_on_vs_wait_mpc`:** So sánh *bật AHU ngay* vs *chờ 1–3 bước* bằng mô phỏng đường chân trời ngắn (`_simulate_ahu_horizon_cost()`).
- **Kết quả:** All-30 chính thức `(8.640) = 0.006853`, **thắng `30/30` kịch bản** trước v7 (Dev `0.009715`, Val `0.007171`, Holdout `0.003672`), **Kaggle Public LB = `0.00977` (`59092638`)**.
