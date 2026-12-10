# v09 — Bậc thang tải nội sinh 5×, Pre-heat khối nhiệt chậm (Slab) & Pontryagin cuối ngày

- **Mã nguồn:** [controller_v9.py](controller_v9.py)
- **4 mảnh ghép giải quyết 3 giai đoạn chuyển tiếp khó nhất trong ngày:**
  1. **`use_gain_step_model`:** Tách phần tăng tải nội sinh gấp `5×` khi chuyển từ ngoài giờ sang giờ làm (`06:00` bật, `19:00` tắt), đồng bộ đúng độ trễ cảm biến `cm_lag3..cm_now` và thích nghi theo diện tích phòng `A_i`.
  2. **`use_slab_precond`:** Tính thời gian pre-heat dựa trên độ thiếu hụt khối nhiệt chậm (`slab_deficit_thresh_k = 17.5 K`) và lực cản kéo nhiệt vào tường/sàn sau cuối tuần lạnh sâu.
  3. **`use_pontryagin_eod` & `use_opt_boiler_dp_eod`:** Trong 30 phút – 2.1 giờ cuối ngày trước `19:00`, nới biên & xả dần nhiệt dư đang tích trong bồn nước nóng (`Boiler`, dung tích nhiệt `6.27 MJ/K`) để tắt sớm thay vì đổ nhiệt thừa qua đêm.
- **Kết quả:** All-30 chính thức `(8.640) = 0.006800`, thắng `29/30` kịch bản trước v8 (Dev `0.009626`, Val `0.007135`, Holdout `0.003641`), **Kaggle Public LB = `0.00974` (`59243244`)**.
