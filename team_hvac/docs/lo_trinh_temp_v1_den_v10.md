# Lộ trình thực nghiệm: từ bộ điều khiển vật lý v1 đến v10

Tài liệu để đọc trên điện thoại. Mở bằng trình duyệt GitHub; không cần mở workspace trên máy tính.

Mục tiêu là tự đi lại quá trình: **chạy bản nền → tìm lỗi → đặt giả thuyết → sửa một cơ chế → chạy đối chứng → giữ hoặc bỏ**. Mỗi số phiên bản là một mốc phát triển; một phiên bản có thể cần nhiều thí nghiệm nhỏ.

## Đọc gì trước?

- Muốn hiểu cách phát triển nhánh vật lý trong `temp/`: đọc tài liệu này từ đầu.
- Muốn xem bộ nghiên cứu PID + PPO của 14 ngày: [README và kết quả](../README.md).
- Muốn đọc bản tổng hợp có biểu đồ: [Báo cáo PDF 13 trang](../../output/day14/Report.pdf).
- Muốn xem công việc theo ngày: [Nhật ký dự án](nhat_ky.md).

Nhánh vật lý trong `temp/` và nhánh PID + Residual PPO trong `team_hvac/` có mã, mô hình và kết quả riêng. Không gán điểm của nhánh này cho nhánh kia.

Các tên tệp `temp/...` bên dưới chỉ vị trí mã trong workspace. Tại thời điểm viết tài liệu, thư mục `temp/` chưa được đưa vào Git; tài liệu này không tạo liên kết giả tới các mã chưa có trên GitHub.

## 1. Bài toán đang điều khiển gì?

Một tòa có nhiều phòng, mỗi phòng có nhiệt độ và nhu cầu khác nhau. Bộ điều khiển phải giữ tiện nghi khi có người, đồng thời hạn chế chi phí năng lượng và phát thải.

- **AHU:** xử lý và cấp gió chung cho một nhóm phòng.
- **VAV:** điều chỉnh lượng gió và sưởi lại gió cho một phòng.
- **Damper:** cửa điều tiết gió.
- **Reheat:** van sưởi lại gió bằng nước nóng.
- **SAT:** nhiệt độ gió cấp.
- **Recirculation/recirc:** tỷ lệ gió hồi trong luồng gió trộn.
- **Preconditioning:** chuẩn bị nhiệt trước giờ sử dụng.
- **Coasting:** tận dụng trạng thái nhiệt sẵn có để giảm vận hành trong một khoảng thời gian.
- **Observer:** bộ ước lượng một trạng thái khó đo trực tiếp từ mô hình và quan sát.

Một bước mô phỏng dài 5 phút. Điểm càng thấp càng tốt. Khi so hai phiên bản, phải giữ cùng kịch bản, thời lượng và cấu hình ngẫu nhiên.

## 2. Quy trình bắt buộc cho một lần nâng cấp

### Bước A: tái lập bản hiện tại

Chạy lại bản hiện tại và lưu điểm từng kịch bản. Kiểm tra đúng code, đúng tham số, đúng số bước. Kết quả cũ chỉ là mốc đối chiếu cho đến khi tự chạy lại được.

### Bước B: tìm một lỗi cụ thể

Ví dụ: phòng lạnh liên tục, dự báo lệch có hệ thống, thiết bị bật quá nhiều, hoặc mất tiện nghi lúc 06:00.

### Bước C: viết giả thuyết trước khi sửa

Mẫu ghi:

> Tôi quan sát thấy ... trên kịch bản ... Tôi nghi nguyên nhân là ... Nếu đúng, thay đổi ... phải làm chỉ số ... cải thiện. Nếu chỉ số đó không thay đổi hoặc điểm tổng xấu đi, giả thuyết chưa được ủng hộ.

### Bước D: thay một cơ chế

Ưu tiên công tắc bật/tắt, giữ nguyên các tham số khác. Nếu một phiên bản có nhiều cơ chế mới, chia thành nhiều phép thử.

### Bước E: chạy đối chứng

Chấm bản cũ và ứng viên trên cùng điều kiện. So cả điểm trung bình, từng kịch bản và phân rã tổn thất. Kiểm tra lịch occupancy/cấu hình ngẫu nhiên khớp nhau nếu cần.

### Bước F: ghi quyết định

Giữ, bỏ hoặc cần thêm bằng chứng. Không mặc định bản số lớn hơn phải tốt hơn. Không xóa kết quả âm.

## 3. V1: xây bộ điều khiển vật lý ban đầu

**Mã:** `temp/physics_controller.py`, lớp `PhysicsOptimalPolicy`.

**Làm gì:** đọc quan sát, dự báo nhiệt độ, ước lượng công suất nhiệt cần thiết và chọn lệnh AHU/VAV. Có các tình huống giữ tiện nghi, chuẩn bị nhiệt và giảm/tắt thiết bị ngoài giờ.

**Cần học:** đường đi từ nhiệt độ quan sát đến lệnh thiết bị trong `get_action()`. Xác định từng đại lượng đang ở K, W hay action chuẩn hóa.

**Thí nghiệm đầu tiên:** chạy PID gốc và v1 trên cùng 5 kịch bản Dev × 2.016 bước. Tách tiện nghi, năng lượng/carbon lúc có người và lúc trống.

**Kết quả cũ để đối chiếu:** PID `0,116490`, v1 `0,170406`. V1 còn kém PID. V1 giảm tổn thất ngoài giờ nhưng tăng cả phạt tiện nghi và chi phí trong giờ có người.

**Câu cần trả lời trước khi đi tiếp:** tại sao tiết kiệm được ban đêm mà vận hành ban ngày lại tốn hơn?

## 4. V2: sửa mô hình nhiệt

**Mã:** `temp/physics_controller_v2.py`, lớp `PhysicsOptimalPolicyV2`.

**Làm gì:** sử dụng phép đảo mô hình nhiệt theo Backward Euler và cập nhật đặc tính nhiệt từng phòng online. Hàm mới đáng đọc là `_update_online_model()`.

**Giả thuyết:** v1 tính chưa đúng quan hệ giữa công suất HVAC và biến thiên nhiệt độ, nên cấp thừa hoặc thiếu.

**Cần đo:** sai số dự báo từng bước, công suất yêu cầu, action thực tế và phân rã reward.

**Kết quả lưu:** v2 đạt `0,038186` trên 5 Dev × 2.016 bước, so với v1 `0,170406` trong cùng bộ kết quả.

Không coi toàn bộ mức giảm là bằng chứng riêng cho một thành phần nếu lần chuyển bản đã thay nhiều thứ; cần ablation nếu muốn tách đóng góp.

## 5. V3: bù trễ và tôn trọng giới hạn VAV

**Mã:** `temp/physics_controller_v3.py`, lớp `PhysicsOptimalPolicyV3`.

**Làm gì:** căn thời điểm quan sát và action, dùng dự báo bù trễ, cải thiện tính lưu lượng khi cuộn sưởi chạm giới hạn. Hàm đáng đọc là `_update_online_model_and_predict()`.

**Thí nghiệm 1:** kiểm tra quan sát đang phản ánh trạng thái của bước nào, và so dự báo với nhiệt độ được căn đúng thời gian.

**Thí nghiệm 2:** kiểm tra tăng quạt có còn tăng công suất sưởi hữu ích khi đã bị giới hạn nhiệt độ gió xả hay không.

**Cần đo:** nhiệt độ quan sát/dự báo, action trước đó, lưu lượng, nhiệt độ nước, nhiệt độ gió xả và vi phạm tiện nghi.

**Kết quả lưu:** Dev-5 `0,016795`, Val-5 `0,009334`, mỗi kịch bản 2.016 bước. Không so trực tiếp với điểm trung bình 30 ngày của bản sau.

## 6. V4 và V5: hai hướng xử lý sai lệch kéo dài

### V4: ước lượng tải nhiễu nhiệt

**Mã:** `temp/physics_controller_v4.py`.

Ước lượng phần tải nhiệt chưa được mô hình giải thích; sửa dự báo và thử các luật đầu/cuối ngày.

**Cần kiểm chứng:** observer có làm dự báo bớt lệch trên phòng lớn, giáp ngoài hay không? Có làm phản ứng quá mạnh hoặc dao động không?

### V5: tích phân phần vi phạm tiện nghi

**Mã:** `temp/physics_controller_v5.py`.

Theo mô tả trong tệp, v5 phát triển lại từ nền v3. Nó tích lũy có giới hạn phần vi phạm tiện nghi và giảm dần khi nhiệt độ trở về dải, kết hợp một số thay đổi vận hành.

**Cần kiểm chứng:** có xóa được sai lệch kéo dài mà không gây quá điều chỉnh không?

V4/v5 là ví dụ vì sao lịch sử không phải một chuỗi bắt buộc giữ mọi thay đổi. Phải so từng hướng với nền phù hợp và giữ kết quả âm.

## 7. V6 và V6b: tối ưu công suất thực và sửa sai số dự báo

### V6: chọn economizer theo tổng công suất

**Mã:** `temp/physics_controller_v6.py`.

Thử lựa chọn gió ngoài/làm lạnh theo tổng điện quạt và chiller, xét nhiệt độ nước thực tế và cải thiện hồi nhiệt.

**Câu hỏi:** dùng gió ngoài có giảm tổng chi phí hay chỉ giảm chiller nhưng làm quạt tốn hơn?

**Hàm đáng đọc:** `_choose_cooling_sat_and_recirc()`.

### V6b: phản hồi sai số bộ dự báo

**Mã:** `temp/physics_controller_v6b.py`.

Thêm hiệu chỉnh sai số dự báo theo kiểu Luenberger, với quan sát và dự báo được căn thời gian.

**Câu hỏi:** bộ dự báo có liên tục cho rằng phòng ấm hơn thực tế, làm bộ điều khiển cấp thiếu nhiệt không?

**Thí nghiệm:** giữ các phần khác, bật/tắt hiệu chỉnh, so sai số dự báo, vi phạm tiện nghi và năng lượng. Nếu dự báo tốt hơn nhưng điểm tổng xấu hơn vẫn phải phân tích.

## 8. V7, V7b, V7c: nhận dạng online và lịch vận hành

**Mã:** các tệp `physics_controller_v7.py`, `physics_controller_v7b.py`, `physics_controller_v7c.py`.

Các hướng phát triển trong chặng này gồm:

1. Cải thiện nhận dạng đặc tính nhiệt online, giảm ảnh hưởng của tải nền lên ước lượng.
2. Căn thời điểm action với thời điểm simulator chấm reward.
3. Tính thời điểm bắt đầu chuẩn bị nhiệt từ độ thiếu nhiệt và khả năng thiết bị.
4. Điều khiển nhiệt độ nước theo nhu cầu, tận dụng nhiệt còn trong bồn.
5. Xử lý biến động nhiệt nội sinh đầu ca.
6. Thử khai thác quán tính nhiệt theo ngày và xử lý phòng lớn sau thời gian nghỉ dài.

**Chia thí nghiệm:** một phép cho căn thời gian, một phép cho preconditioning, một phép cho boiler. Không bật đồng thời tất cả rồi gán mức cải thiện cho một ý tưởng.

**Cần đo:** tiện nghi lúc 06:00, tổn thất sáng thứ Hai, thời gian AHU chạy trước giờ làm, năng lượng ngoài giờ và nhiệt còn trong bồn cuối ngày.

## 9. V8: tối ưu phương án vận hành và biên an toàn

**Mã:** `temp/physics_controller_v8.py` và `physics_controller_v8b.py`.

V8 có nhiều công tắc nên nên coi là một nhóm thí nghiệm:

- `use_geom_gcap`: khởi tạo đặc tính nhiệt từ hình học phòng.
- `use_exact_mixed_sat`: thử các phương án nhiệt độ gió cấp và tỷ lệ hồi gió theo chi phí.
- `use_newsvendor_margin`: điều chỉnh khoảng đệm tiện nghi theo sai số dự báo.
- `use_on_vs_wait_mpc`: so bật ngay với chờ thêm một bước bằng dự báo ngắn hạn.
- `use_adaptive_holiday`: điều chỉnh điều kiện nhận biết ngày không có người.

Các hàm đáng đọc: `_extract_room_areas_m2()`, `_eval_ahu_candidate()`, `_choose_sat_and_recirc_exact()`, `_simulate_ahu_horizon_cost()`.

**Phép thử nên có:** nền cũ; bật riêng từng cơ chế; tổ hợp được chọn; tắt từng thành phần khỏi tổ hợp để xem có thực sự cần không.

**Kết quả lịch sử:** báo cáo Full-30 v8 lưu Dev `0,009715`, Val `0,007171`, mỗi kịch bản 8.640 bước. Cần đúng snapshot code và tham số mới đối chiếu được.

Trong cấu hình cuối lưu của v8, `use_smart_precond` và `use_min_tw_boiler` bị tắt. Có code cho một ý tưởng không đồng nghĩa nó được giữ trong bản cuối.

## 10. V9: xử lý đầu ca, sàn lạnh sâu và cuối ngày

**Mã:** `temp/physics_controller_v9.py`.

Các nhóm thay đổi cần tách để kiểm chứng:

- `use_gain_step_model`: mô hình hóa biến động nhiệt nội sinh khi lịch tiện nghi thay đổi.
- `use_slab_precond`: chuẩn bị nhiệt có xét khối nhiệt chậm/sàn sau thời gian lạnh sâu.
- `use_opt_boiler_dp_eod`: phối hợp nhiệt độ nước, áp suất bơm và sử dụng nhiệt trong bồn cuối ngày.
- `use_pontryagin_eod`: điều chỉnh giảm tải/tắt gần cuối giờ sử dụng.

**Cần đo:** vi phạm đầu ca, tổn thất sáng sau cuối tuần, điện bơm, gas, nhiệt còn trong bồn và tiện nghi trước khi tan ca.

**Kết quả lịch sử:** Full-30 v9 lưu Dev `0,009626`, Val `0,007135`, mỗi kịch bản 8.640 bước. Đây là các trung bình theo tập riêng, không gộp với kết quả 7 ngày.

## 11. V10: quan sát nhiệt hai nút và suy luận phòng trống

**Mã:** `temp/physics_controller_v10.py`.

Nên chia thành ít nhất ba chặng:

### A. Quan sát nhiệt hai nút

Tách nhiệt không khí khỏi khối nhiệt chậm như sàn/tường. Tái dựng công suất HVAC đã tác động để phân biệt phần biến thiên nhiệt do thiết bị với tải khác.

**Hàm:** `_observe_and_predict_2node()`, `_replay_exact_hvac_air_reheat()`, `_record_action_for_2node()`.

**Cần kiểm chứng:** sai số dự báo/tải có giảm so với v9 khi chưa dùng suy luận occupancy không?

### B. Suy luận occupancy theo tín hiệu nhiệt

Dùng quan sát hiện tại/quá khứ, tổng số người và tín hiệu nhiệt để suy luận phòng nào có thể đã trống. Đây không phải cảm biến đo trực tiếp số người từng phòng.

**Hàm:** `_update_thermal_occupancy()`, `_reset_daily_occ_state()`, `_refresh_released_mask()`.

**Cần kiểm chứng:** số phòng kết luận trống đúng/sai, mức giảm năng lượng và phạt tiện nghi. Đặc biệt theo dõi trường hợp kết luận trống khi vẫn có người.

### C. Các guard và tối ưu phụ

Kiểm tra lịch tiện nghi từ observation, giải mã occupancy, giới hạn giảm tải và xử lý các loại thiết bị khác nhau. Các cơ chế pulse-sleep/bang-bang là ứng viên riêng, không mặc định phải bật.

**Cần kiểm chứng:** khi không đủ bằng chứng hoặc tín hiệu nhiễu, policy có quay về hành vi bảo thủ hợp lý không?

### Phải phân biệt các bản v10

`full30_v10_official_summary.json` lưu cấu hình `1_v10_core_occ`, mã băm controller bắt đầu `0b3f161b`. `locked_v10.json` hiện khóa `v10_guarded_precool`, mã băm bắt đầu `6fd20f2f`.

Vì vậy không lấy điểm Full-30 của bản core để tự gán cho code guarded hiện tại. Mỗi kết quả phải ghép đúng **snapshot code + tham số + danh sách kịch bản + thời lượng**.

## 12. Bắt đầu thực hành trên máy

Chạy từ gốc dự án. Hai lệnh đầu tiên nên là PID gốc và v1 trên cùng tập:

```powershell
New-Item -ItemType Directory -Force temp/repro_learning | Out-Null

./.venv/Scripts/python.exe temp/eval_harness.py --policy pid_water --split fast5_dev --steps 2016 --workers 5 --out temp/repro_learning/pid_dev5.json

./.venv/Scripts/python.exe temp/eval_harness.py --policy physics_controller:PhysicsOptimalPolicy --split fast5_dev --steps 2016 --workers 5 --out temp/repro_learning/v1_dev5.json
```

Tiếp theo có thể dùng cùng bộ chạy với policy `physics_controller_v2:PhysicsOptimalPolicyV2` và `physics_controller_v3:PhysicsOptimalPolicyV3`, luôn ghi vào tệp kết quả mới.

Trước khi chuyển bản, viết được một trang giải thích: bản hiện tại đang sai ở đâu, bằng chứng nào cho thấy điều đó, thay đổi tiếp theo giải quyết cơ chế gì và kết quả nào sẽ khiến mình bỏ ý tưởng.

## 13. Mẫu nhật ký cho mỗi thí nghiệm

```text
Mã thí nghiệm:
Bản nền và SHA-256:
Ứng viên và SHA-256:

Vấn đề quan sát được:
Giả thuyết:
Thay đổi duy nhất:
Kỳ vọng và điều kiện bác bỏ:

Tập / kịch bản / số bước / cấu hình seed:
Điểm bản nền:
Điểm ứng viên:
Tiện nghi / năng lượng có người / năng lượng trống:
Kịch bản cải thiện:
Kịch bản xấu đi:

Quyết định giữ hoặc bỏ:
Hạn chế và bước tiếp theo:
Đường dẫn code, cấu hình, log, biểu đồ:
```

## 14. Trình bày kết quả một cách kiểm chứng được

- Phân biệt phần đọc từ mã có sẵn, tự sửa/tái triển khai và tự chạy lại.
- Không coi chú thích đầu tệp là bằng chứng thực nghiệm; kiểm tra bằng log và thí nghiệm.
- Không so điểm khác tập hoặc khác thời lượng như thể đó là cùng một phép đo.
- Chọn trên Dev, xác nhận trên Validation; đặt tiêu chí trước khi nhìn kết quả.
- Nhánh cũ đã xem All-30 nhiều lần. Các số Hold-out cũ là kết quả lịch sử, không còn là phép kiểm tra hoàn toàn chưa quan sát cho quá trình phát triển mới.
- Nếu cần đánh giá cuối độc lập hơn, dành trước cấu hình ngẫu nhiên/kịch bản mới và không dùng nó để tiếp tục tune.

## Nguồn đã đối chiếu

Tài liệu tổng hợp từ các tệp mã `physics_controller*.py`, bộ chạy `eval_harness.py`, các kết quả `res_phys_*.json`, các ablation v8/v9/v10, `full30_v8_official_summary.json`, `full30_v9_official_summary.json`, `full30_v10_official_summary.json` và `locked_v10.json` trong workspace.

Các số nêu trên là số đã lưu trong hồ sơ cũ, chưa được chạy lại toàn bộ trong phiên soạn tài liệu. Ngày soạn: 07/12/2026. Codex hỗ trợ đọc mã và tổng hợp; không ghi nhận thay việc người học tự triển khai hoặc tự làm thí nghiệm.
