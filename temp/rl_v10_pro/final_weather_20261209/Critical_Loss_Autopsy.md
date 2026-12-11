# Audit bản Kaggle 59570854 (0,00916)

Chấm trực tiếp mã nhúng trong notebook đã nộp; SHA-256 được khóa trước lượt này. Đối chứng giữ cùng trọng số ES, chỉ tắt weather. Fresh simulator và checksum occupancy khớp từng cặp.

Hold-out ở đây là chấm mù đối với checkpoint đã khóa; các tòa từng được đánh giá trong lịch sử dự án. Không coi đây là tập chưa ai từng xem. Không dùng Hold-out/Stress để tối ưu hoặc chọn checkpoint mới.

## holdout: 10 kịch bản × 8640 bước

- Bản 59570854: **0.003422243**.
- Cùng ES, tắt weather: 0.003420950.
- Thay đổi điểm: +0.0378%; thắng 4/10.
- False-release room-steps: 0; độ lệch nhiệt lớn nhất khi có người: 0.583 K.

| Thành phần | Điểm/bước | % tổng điểm |
|---|---:|---:|
| Tiện nghi | 0.000017850 | 0.52% |
| Năng lượng + carbon khi có người | 0.003230728 | 94.40% |
| Năng lượng + carbon khi trống | 0.000173664 | 5.07% |

Nếu tách theo loại phạt: energy chiếm 65.68%, carbon 33.80%, comfort 0.52%.

### Weather thay đổi thành phần nào?

Delta dưới đây = bật weather − tắt weather; số âm là giảm loss.

| Thành phần | Delta điểm/bước |
|---|---:|
| comfort | +0.000002123 |
| occupied_ec | -0.000000724 |
| unoccupied_ec | -0.000000106 |

Weather tiết kiệm E+C nhưng phần tiện nghi tăng lớn hơn phần tiết kiệm, nên tổng loss xấu nhẹ.

**Ưu tiên autopsy:** 88.56% phạt tiện nghi nằm ở buổi sáng; E+C trước giờ mở cửa chiếm 4.36% tổng loss. Tối ưu AHU lead/hysteresis cần cân đối chi phí chuẩn bị và tiện nghi lúc mở cửa.

### Năm kịch bản mất điểm nhiều nhất

| Kịch bản | Điểm | Tiện nghi | E+C có người | E+C trống |
|---|---:|---:|---:|---:|
| building_train_4/singapore_3 | 0.006342 | 0.000010 | 0.006082 | 0.000250 |
| building_train_4/atlanta_5 | 0.006081 | 0.000007 | 0.005971 | 0.000103 |
| building_train_5/singapore_4 | 0.005178 | 0.000038 | 0.005005 | 0.000135 |
| building_train_4/denver_2 | 0.004327 | 0.000017 | 0.003656 | 0.000654 |
| building_train_5/atlanta_6 | 0.003995 | 0.000017 | 0.003943 | 0.000035 |

### Giai đoạn mất điểm

| Giai đoạn | Tiện nghi | E+C có người | E+C trống |
|---|---:|---:|---:|
| unoccupied_day | 0.0000000 | 0.0000000 | 0.0000189 |
| unoccupied_night | 0.0000000 | 0.0000000 | 0.0000056 |
| unoccupied_preopen | 0.0000000 | 0.0000000 | 0.0001492 |
| occupied_morning | 0.0000158 | 0.0008987 | 0.0000000 |
| occupied_midday | 0.0000007 | 0.0013949 | 0.0000000 |
| occupied_afternoon | 0.0000013 | 0.0009372 | 0.0000000 |

### Theo nhiệt độ ngoài trời

| Vùng OAT | Tiện nghi | E+C có người | E+C trống |
|---|---:|---:|---:|
| above_20C | 0.0000075 | 0.0023084 | 0.0000529 |
| 9_to_20C | 0.0000022 | 0.0002892 | 0.0000106 |
| below_5C | 0.0000054 | 0.0004517 | 0.0000944 |
| 5_to_9C | 0.0000028 | 0.0001814 | 0.0000158 |

### Năng lượng thiết bị trung bình mỗi kịch bản

| Thiết bị | kWh trong toàn horizon |
|---|---:|
| Quạt | 760.78 |
| Điện làm lạnh | 4,520.14 |
| Nhiên liệu sưởi | 4,229.59 |
| Bơm | 18.17 |

Các kWh này giúp nhận diện tải thiết bị; không phải tỷ trọng điểm vì giá năng lượng và hệ số carbon khác nhau.

### Các phòng đóng góp phạt tiện nghi lớn nhất

| Kịch bản / phòng | Đóng góp vào điểm tập | Max lệch K |
|---|---:|---:|
| building_train_5/denver_3 / room_61 | 0.00000060 | 0.521 |
| building_train_5/phoenix_1 / room_60 | 0.00000043 | 0.298 |
| building_train_5/denver_3 / room_60 | 0.00000037 | 0.243 |
| building_train_5/denver_3 / room_39 | 0.00000033 | 0.583 |
| building_train_5/phoenix_1 / room_61 | 0.00000033 | 0.418 |

### Các đợt tiện nghi xấu nhất

| Kịch bản | Thời điểm | Giai đoạn | OAT °C | Max lệch K | Comfort loss tại bước |
|---|---|---|---:|---:|---:|
| building_train_5/phoenix_1 | 2023-02-07 06:00:00 | occupied_morning | 3.0 | 0.298 | 0.035764 |
| building_train_5/phoenix_1 | 2023-02-08 06:00:00 | occupied_morning | 4.2 | 0.528 | 0.035083 |
| building_train_5/denver_3 | 2023-04-19 06:00:00 | occupied_morning | 2.0 | 0.439 | 0.032786 |
| building_train_5/denver_3 | 2023-04-20 06:00:00 | occupied_morning | 5.6 | 0.521 | 0.031982 |
| building_train_5/denver_3 | 2023-04-18 06:00:00 | occupied_morning | 1.0 | 0.225 | 0.026979 |

Trong các bước có người, số bước có ít nhất một phòng vượt biên tiện nghi: >0.5 K: 3/31346; >1 K: 0/31346; >2 K: 0/31346.

Đóng góp tiện nghi được tính theo đúng hàm productivity của simulator và kiểm tra cộng khớp reward. Đây là phân bổ phạt tiện nghi, không phải ước lượng tác động nhân quả của từng hành động.

## stress: 7 kịch bản × 2880 bước

- Bản 59570854: **0.020849739**.
- Cùng ES, tắt weather: 0.020854223.
- Thay đổi điểm: -0.0215%; thắng 2/7.
- False-release room-steps: 19; độ lệch nhiệt lớn nhất khi có người: 4.414 K.

| Thành phần | Điểm/bước | % tổng điểm |
|---|---:|---:|
| Tiện nghi | 0.000417209 | 2.00% |
| Năng lượng + carbon khi có người | 0.016357001 | 78.45% |
| Năng lượng + carbon khi trống | 0.004075529 | 19.55% |

Nếu tách theo loại phạt: energy chiếm 35.45%, carbon 62.55%, comfort 2.00%.

### Weather thay đổi thành phần nào?

Delta dưới đây = bật weather − tắt weather; số âm là giảm loss.

| Thành phần | Delta điểm/bước |
|---|---:|
| comfort | +0.000000150 |
| occupied_ec | -0.000004607 |
| unoccupied_ec | -0.000000026 |

Weather tiết kiệm E+C nhiều hơn phần phạt tiện nghi tăng thêm, nên tổng loss tốt nhẹ.

**Ưu tiên autopsy:** 91.45% phạt tiện nghi nằm ở buổi sáng; E+C trước giờ mở cửa chiếm 17.58% tổng loss. Tối ưu AHU lead/hysteresis cần cân đối chi phí chuẩn bị và tiện nghi lúc mở cửa.

### Năm kịch bản mất điểm nhiều nhất

| Kịch bản | Điểm | Tiện nghi | E+C có người | E+C trống |
|---|---:|---:|---:|---:|
| building_train_7/minneapolis_2 | 0.026684 | 0.000523 | 0.021506 | 0.004654 |
| building_1206/minneapolis_1 | 0.025152 | 0.001065 | 0.019004 | 0.005083 |
| building_1202/fairbanks_3 | 0.022597 | 0.000763 | 0.017109 | 0.004724 |
| building_1204/denver_1 | 0.021299 | 0.000293 | 0.015602 | 0.005404 |
| building_1206/phoenix_5 | 0.018468 | 0.000010 | 0.017203 | 0.001255 |

### Giai đoạn mất điểm

| Giai đoạn | Tiện nghi | E+C có người | E+C trống |
|---|---:|---:|---:|
| unoccupied_day | 0.0000000 | 0.0000000 | 0.0003875 |
| unoccupied_night | 0.0000000 | 0.0000000 | 0.0000230 |
| unoccupied_preopen | 0.0000000 | 0.0000000 | 0.0036650 |
| occupied_morning | 0.0003815 | 0.0064581 | 0.0000000 |
| occupied_midday | 0.0000227 | 0.0066480 | 0.0000000 |
| occupied_afternoon | 0.0000130 | 0.0032510 | 0.0000000 |

### Theo nhiệt độ ngoài trời

| Vùng OAT | Tiện nghi | E+C có người | E+C trống |
|---|---:|---:|---:|
| below_5C | 0.0004147 | 0.0137054 | 0.0038961 |
| 5_to_9C | 0.0000010 | 0.0001639 | 0.0000001 |
| 9_to_20C | 0.0000001 | 0.0000302 | 0.0000000 |
| above_20C | 0.0000014 | 0.0024575 | 0.0001793 |

### Năng lượng thiết bị trung bình mỗi kịch bản

| Thiết bị | kWh trong toàn horizon |
|---|---:|
| Quạt | 1,012.13 |
| Điện làm lạnh | 2,376.78 |
| Nhiên liệu sưởi | 21,521.56 |
| Bơm | 119.29 |

Các kWh này giúp nhận diện tải thiết bị; không phải tỷ trọng điểm vì giá năng lượng và hệ số carbon khác nhau.

### Các phòng đóng góp phạt tiện nghi lớn nhất

| Kịch bản / phòng | Đóng góp vào điểm tập | Max lệch K |
|---|---:|---:|
| building_1202/fairbanks_3 / room_49 | 0.00003047 | 4.305 |
| building_1206/minneapolis_1 / room_28 | 0.00002327 | 3.321 |
| building_train_7/minneapolis_2 / room_32 | 0.00002114 | 3.291 |
| building_1206/minneapolis_1 / room_91 | 0.00002010 | 3.809 |
| building_train_8/fairbanks_3 / room_12 | 0.00002007 | 3.083 |

### Các đợt tiện nghi xấu nhất

| Kịch bản | Thời điểm | Giai đoạn | OAT °C | Max lệch K | Comfort loss tại bước |
|---|---|---|---:|---:|---:|
| building_train_8/fairbanks_3 | 2023-03-28 06:00:00 | occupied_morning | -10.0 | 3.083 | 0.158861 |
| building_train_7/minneapolis_2 | 2023-02-21 06:05:00 | occupied_morning | -15.1 | 2.522 | 0.157603 |
| building_1206/minneapolis_1 | 2023-01-13 06:05:00 | occupied_morning | -16.1 | 3.809 | 0.139765 |
| building_1204/denver_1 | 2023-01-23 06:00:00 | occupied_morning | -6.1 | 1.580 | 0.128190 |
| building_1206/minneapolis_1 | 2023-01-12 06:00:00 | occupied_morning | -7.8 | 2.041 | 0.126738 |

Trong các bước có người, số bước có ít nhất một phòng vượt biên tiện nghi: >0.5 K: 290/7017; >1 K: 188/7017; >2 K: 85/7017.

### False release theo phòng

| Kịch bản / phòng | Room-steps có người nhưng bị release | Comfort loss của phòng / điểm tập |
|---|---:|---:|
| building_1206/minneapolis_1 / room_24 | 19 | 0.000001025 |

Đây là số room-steps, không phải số sự kiện độc lập. Nhiều bước có thể thuộc cùng một đợt release sai. Comfort loss ở cột cuối là toàn episode của phòng, không phải tác động nhân quả chỉ do các bước release sai.

Đóng góp tiện nghi được tính theo đúng hàm productivity của simulator và kiểm tra cộng khớp reward. Đây là phân bổ phạt tiện nghi, không phải ước lượng tác động nhân quả của từng hành động.

## Giả thuyết cho đúng một lượt cloud cuối

Weather hiện nhân giảm biên độ hai đầu ra zone-margin của RL, không thay trực tiếp toàn bộ biên tiện nghi. Actor ES cũ được tối ưu khi chưa áp dụng weather nên điểm vận hành sau khi kết hợp chưa được tối ưu chung.

Thử CRN ES chung 388 trọng số head + 3 tham số t_lo, t_hi, factor trên encoder và physics đã khóa. Bổ sung kịch bản Dev ôn hòa của cả hai tòa. Dùng horizon đủ dài để bao gồm phục hồi sau cuối tuần. Giữ baseline 0,00916 nếu ứng viên không vượt gate đã đặt trước trên Dev và Val-Full.

Mức phạt còn lại không đồng nghĩa toàn bộ là dư địa có thể lấy được. Một phần đến từ tải nhiệt/giới hạn thiết bị. Phép thử mới chỉ kiểm chứng giả thuyết hiệu chỉnh chung; chưa có bằng chứng tăng điểm Kaggle trước khi chạy/chấm.

## Biểu đồ tổng hợp

![Cơ cấu loss và delta weather](loss_autopsy.png)