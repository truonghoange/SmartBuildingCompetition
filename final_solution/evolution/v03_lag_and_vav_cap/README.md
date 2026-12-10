# v03 — Bù trễ 1 bước (Smith Predictor) & Trần gió sưởi VAV `35°C` (`PhysicsOptimalPolicyV3`)

- **Mã nguồn:** [controller.py](controller.py)
- **3 phát hiện vật lý quyết định:**
  1. **Quan sát trễ 1 bước:** Trong simulator, `obs(t)` trả về nhiệt độ *trước khi* hành động vừa gửi kịp tác động đầy đủ → cần Smith Predictor 1 bước căn đúng pha (`_update_online_model_and_predict()`).
  2. **Giới hạn VAV Coil-Saturation Knee (`308.15 K = 35°C`):** Trong `starter-kit/smart_buildings/smart_control/simulator/vav.py`, gió thổi ra khỏi VAV bị khóa trần ở `35°C`. Nếu gió lạnh ngoài trời làm SAT thấp mà vẫn ép tăng áp suất quạt thì lưu lượng gió tăng $\implies$ cần đốt nhiều nước nóng hơn và hút thêm gió ngoài `-30°C` làm phản tác dụng! v03 kẹp lưu lượng ở điểm gối bão hòa cuộn sưởi.
  3. **ASHRAE Guideline 36 Trim & Respond:** Tối ưu áp suất tĩnh quạt và áp suất bơm nước nóng thay vì giữ trần cứng.
- **Kết quả:** `Dev-5 (2.016) = 0.016795`, `Val-5 (2.016) = 0.009334` (**giảm >2.2×** so với v02!).
