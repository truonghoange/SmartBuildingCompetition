# Ghi chú vấn đáp: HVAC và Residual PPO

Tài liệu ôn tập do Codex hỗ trợ soạn; không phải biên bản các thành viên đã bảo vệ.

## 1. Bài toán đang tối ưu gì?

Giảm điểm phạt tổng hợp của tiện nghi, chi phí năng lượng và carbon. Điểm là trị tuyệt đối reward trung bình, thấp hơn tốt hơn. Giảm 11,10% điểm không đồng nghĩa tiết kiệm 11,10% điện.

## 2. AHU và VAV khác nhau thế nào?

AHU cấp gió chung cho nhiều phòng; VAV phân phối gió và sưởi lại từng phòng. Trong simulator, AHU làm lạnh, VAV dùng nước nóng để sưởi. Tăng reheat khi AHU không cấp gió có thể không có tác dụng mong muốn.

## 3. Vì sao chọn chuẩn bị nhiệt sớm 60 phút?

Tòa có quán tính nhiệt. Chờ tới lúc người đến mới bật dễ chịu phạt đầu ca. Precondition60 dùng cờ sắp vào giờ tiện nghi để đổi tạm dải eco sang dải tiện nghi, cải thiện 14,709% Val-Full cùng bộ chấm. Nó chưa đạt đúng ngưỡng 15% G2 nên nhật ký ghi ngoại lệ.

## 4. Vì sao không tắt hết thiết bị khi vắng người?

Tắt giảm chi phí ngoài giờ nhưng có thể làm phòng lạnh sâu hoặc tích nhiệt; tốn chi phí hồi nhiệt và mất tiện nghi khi người quay lại. Có log dao động sau bật lại; integral windup là giả thuyết từ code/log, chưa phải kết luận nhân quả đã kiểm chứng riêng.

## 5. Residual PPO làm gì so với PID?

Lệnh cuối = clip(lệnh PID + scale × residual, -1, 1). E2a chỉ sửa damper và reheat từng phòng. Khi scale hoặc residual bằng 0, action và reward được test khớp PID. PID tiếp tục quyết định hệ thống trung tâm.

## 6. Vì sao một mạng dùng cho tòa 30 và 85 phòng?

Cùng encoder và actor xử lý từng hàng đặc trưng phòng. Critic gộp trung bình các phòng thật. Batch đệm và mask loại hàng không tồn tại, cả trong critic và log xác suất. Test hoán vị kiểm tra actor đổi theo thứ tự phòng và critic không đổi.

## 7. Actor biết những gì?

E2a hiện chỉ có nhiệt độ phòng. Nó không nhận lịch người, xu hướng nhiệt, giá điện hay nhiệt độ gió cấp. Cần nói rõ giới hạn này; không mô tả đầu vào giàu thông tin hơn code.

## 8. .sum và .mean khác nhau thế nào?

.sum cho log tỷ số chung, .mean chia log tỷ số cho số kênh d, tạo tỷ số r^(1/d). Cùng mức clip khi đó không cùng mức ràng buộc trên toàn lệnh. Phải xem joint_clip_fraction và joint_approx_kl. Thí nghiệm này .sum tốt hơn; không kết luận .mean luôn sai cho mọi bài toán.

## 9. Vì sao chọn update 75 thay vì 120?

Update 75 tốt nhất trên Val-Fast; update 120 đã kém PID. Checkpoint cuối không đảm bảo tốt nhất. Sau chọn bằng Val-Fast cần Val-Full 30 ngày; mức giảm thực chỉ 3,44%, nhỏ hơn 12,17% của sàng lọc 7 ngày.

## 10. PPO có thật sự học không?

Đo dịch chuyển trọng số, clip/KL, phần residual bị chặn và mức thay đổi action thực. E2a có khoảng 36,85% hiệu chỉnh thử bị chặn nhưng action vẫn đổi. Hai nhánh .mean có trọng số/action đổi nhiều mà điểm xấu; vấn đề không chỉ là mạng đứng yên.

## 11. E2c có ích không?

E2c thêm quyền sửa nhiệt độ gió cấp và áp suất AHU, khởi tạo từ E2a. Nó không thắng E2a trên Val-Full: 0,050205 so với 0,048648. Dừng update 80 và giữ mốc 25 theo quy tắc đã ghi.

## 12. Giảm điểm đến từ đâu?

Hold-out: PID gốc 0,038582; PID cải tiến 0,035006 (giảm 9,27%); thêm E2a 0,034299 (giảm tiếp 2,02%). Tổng giảm 11,10%. Không cộng thẳng hai phần trăm vì mẫu số khác nhau.

## 13. Tập Hold-out có hoàn toàn chưa ai xem không?

Trong quy trình PID/PPO, ghi khóa G4 trước khi chấm. Nhưng nhánh physics riêng từng xem All-30 nên không khẳng định toàn đội chưa từng biết thông tin Hold-out. Cần nói đúng phạm vi độc lập của từng nhánh.

## 14. Vì sao báo cáo có hai số baseline Val?

0,059071 là PID gốc Châu chạy lại; khoảng 0,055549 là trung bình từ baseline_returns đi kèm. Chúng khác điều kiện tạo số. Các tỷ lệ PID ablation dùng cùng lô Châu; PPO dùng các lượt PID nền và actor chạy cặp.

## 15. Notebook NumPy có đúng với PyTorch không?

Có kiểm tra sai số xuất actor và đối chiếu từng action với simulator. Biên bản cuối nằm trong results/day13/notebook_verification.json. Thời gian suy luận đo local không bảo đảm y hệt phần cứng Kaggle.

## 16. E4 ngày 11 thử gì và chọn thế nào?

Chỉ giảm scale 0,2 xuống 0,1, không train lại hoặc tìm thêm tham số. Đọc protocol.json và decision.json để trình bày đúng kết quả thực. Không dùng Hold-out để đổi scale.

## 17. Nhánh physics có điểm tốt hơn thì sao?

Đây là một phương pháp khác, cần notebook/hash và nguồn số riêng. Không dùng điểm physics để quảng bá E2a. Không khẳng định RL thắng mọi bộ điều khiển vật lý. Khi chọn bài thi thực tế phải xem đúng phiên bản đã chấm.

## 18. Ai viết mã và làm bao nhiêu giờ?

Trình bày theo nhật ký: Hoàng quyết định hướng/khóa bản, Chiến bàn giao PID/Optuna, Châu bàn giao chấm/phân tích, Codex hỗ trợ triển khai và chạy nhiều phần. Không điền giờ dự kiến 6 giờ/ngày thành giờ thực. Nhóm cần tự đọc và kiểm chứng trước khi trình bày.
