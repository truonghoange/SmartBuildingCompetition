
# Day 9 — Phân tích các ca điều khiển HVAC

## Thành công 1 — Chuẩn bị nhiệt trước giờ sử dụng ở Singapore

Trên `building_train_2/singapore_1`, `Precondition60PID` đã áp dụng dải tiện nghi từ 05:00 để HVAC có thể làm mát trước khi giờ sử dụng bắt đầu lúc 06:00. Trong khung 06:00–09:00, tỷ lệ phòng lệch dải hơn 1 K giảm từ **12,7% xuống 5,9%** vào sáng thứ Hai và từ **9,9% xuống 5,5%** vào giữa tuần so với `pid_water`. Lượt chạy cho thấy việc làm mát sớm giúp giảm số phòng còn quá nóng đầu giờ.

## Thành công 2 — Residual PPO E2a giảm phạt ở Phoenix

Trên `building_train_8/phoenix_4`, trong lượt Val-Fast 2.016 bước do Châu phân tích, E2a checkpoint 75 giảm điểm từ **0,0858 xuống 0,0745** so với `PID_best`. Điện quạt giảm từ khoảng **3.115 xuống 2.593 kWh**, còn phạt tiện nghi trong giờ có người giảm từ **97,0 xuống 84,1**. Hai khoản cùng giảm trong lượt này, khi E2a điều chỉnh cửa gió và van sưởi lại theo từng phòng.

## Thất bại — Tắt HVAC khi tòa trống ở Singapore

Trên `building_train_2/singapore_1`, bản tắt HVAC khi tòa trống có tỷ lệ phòng lệch dải hơn 1 K trong khung 06:00–09:00 là **69,5% vào sáng thứ Hai** và **48,4% vào giữa tuần**. Sau khi HVAC bật lại, chuỗi nhiệt độ có dao động lớn.

Trong `ShutdownWhenEmptyPID`, code gọi `super().get_action(obs)` trước khi kiểm tra điều kiện tắt. Vì vậy, trạng thái bên trong PID vẫn có thể cập nhật ở những bước mà môi trường nhận lệnh tắt. Một giả thuyết là sai số tích phân tích tụ trong thời gian này và góp phần làm lệnh mạnh khi hệ thống bật lại. Cần ghi trạng thái tích phân của từng AHU quanh thời điểm bật lại để kiểm chứng giả thuyết.
