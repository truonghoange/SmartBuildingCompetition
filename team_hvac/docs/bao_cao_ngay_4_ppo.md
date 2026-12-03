# Báo cáo thực nghiệm PPO Ngày 4

Hoàng đã có quy trình chạy từ observation của simulator đến cập nhật trọng số PPO. Lượt kiểm tra trên CPU hoàn thành **4 update và 1.024 bước mô phỏng** trong **95,95 giây**, tính cả khởi tạo hai môi trường. Cả bốn update ghi đủ năm chỉ số P5 và các chỉ số tối ưu đều hữu hạn. Đây là số liệu kiểm tra luồng huấn luyện trên Dev. [Log từng update](../results/day4_ppo_smoke.json)

## Thiết lập thực nghiệm

| Thành phần | Thiết lập |
| --- | --- |
| Điều khiển nền | `PIDWaterResetPolicy` gốc từ starter kit |
| Simulator | `b1/fairbanks_1` có 39 phòng và `b2/phoenix_6` có 85 phòng |
| Dữ liệu mỗi update | 128 bước mỗi tòa, 256 transition trong batch PPO |
| Dữ liệu cả lượt | 512 bước mỗi tòa, tương đương 42 giờ 40 phút mô phỏng mỗi nơi |
| Mạng | Encoder dùng chung, hai tầng ẩn 64 nút, actor 2 kênh mỗi phòng và critic 1 giá trị mỗi tòa |
| PPO | Adam với learning rate `3e-4`, 4 epoch trên mỗi rollout, minibatch 64, tỉ số clip ở `[0.8, 1.2]` |
| GAE | `gamma = 0.99`, `lambda = 0.95` |
| Điều khiển và loss | `delta_scale = 0.2`, hệ số value loss `0.5`, hệ số entropy `0.001`, chặn chuẩn gradient ở `0.5` |
| Môi trường chạy | CPU, PyTorch `2.15.0+cpu`, một luồng PyTorch, seed `42` |

Mỗi tòa tiếp tục từ observation cuối của update trước. Reward dùng cho PPO là reward simulator trả về ở từng bước.

## Đọc code theo đường đi của một bước

### Từ observation đến actor và critic

`ZoneFeatureExtractor` trả một hàng cho mỗi phòng và một cột nhiệt độ Kelvin. Trong `PerZoneActorCritic.forward()`, mạng đổi nhiệt độ về thang `(T − 295) / 5` để đầu vào của MLP nằm gần 0. Cùng một encoder xử lý mọi hàng. Actor dự đoán hai giá trị trung bình Gaussian cho từng phòng, theo thứ tự damper rồi reheat. Hai độ lệch chuẩn được học và chia sẻ theo từng kênh. Actor khởi tạo với trung bình 0, nên action suy luận lấy theo trung bình ban đầu sẽ cho hiệu chỉnh bằng 0. Lúc train, PPO lấy mẫu Gaussian để khám phá. [Mã actor–critic](../rl/per_zone_actor_critic.py)

Critic lấy trung bình các vector biểu diễn của phòng thật rồi dự đoán một giá trị cho tòa. Đổi thứ tự các phòng thì đầu ra actor đổi theo cùng thứ tự, còn trung bình của critic cho cùng một giá trị trong dung sai số học. Với batch trộn tòa 30, 39 và 85 phòng, `pack_rollouts()` đệm lên 85 hàng. `zone_mask` loại hàng đệm khỏi trung bình của critic. `action_mask` loại cả hàng đệm lẫn van không có trong metadata khỏi tổng log xác suất. [Mã ghép batch](../rl/ppo_trainer.py) · [Deep Sets](https://arxiv.org/abs/1703.06114)

### Từ mẫu Gaussian đến lệnh thiết bị

`collect_rollout()` lưu mẫu Gaussian gốc `z` để tính lại log xác suất và gửi `tanh(z)` sang wrapper. Wrapper ghép đúng các giá trị vào lệnh VAV theo metadata. Với lệnh nền `0.95`, residual `0.5` và scale `0.2`, lệnh trước khi chặn là `1.05` và lệnh gửi đi là `1.0`. Các kênh hệ thống trung tâm và action rời rạc lấy trực tiếp từ PID nền. [Mã wrapper](../rl/wrapper.py)

`squashed_log_prob()` tính log mật độ của action sau `tanh`. Mỗi kênh lấy `log p(z) − log(1 − tanh(z)^2)`. Code tính hạng hiệu chỉnh bằng `softplus` để tránh lấy log của 0 khi `tanh` sát biên. Tổng trên trục phòng và trục action tạo **một log xác suất cho cả lệnh của tòa**.

### Từ reward đến một update PPO

1. `compute_gae()` dùng sai số TD `reward + gamma × V_next − V_current` rồi tích lũy ngược theo `gamma × lambda`. Khi episode kết thúc thật, giá trị tiếp theo bằng 0. Khi hết giới hạn thời gian, hàm vẫn dùng giá trị của observation cuối và dừng truyền advantage qua lần reset. [Bài báo GAE](https://arxiv.org/abs/1506.02438)
2. `ppo_terms()` tính `ratio = exp(logp_mới − logp_cũ)`. Loss actor dùng giá trị nhỏ hơn giữa `ratio × advantage` và `clip(ratio, 0.8, 1.2) × advantage`. Critic học bằng sai số bình phương giữa giá trị dự báo và return ước lượng. Log `entropy` dùng entropy của Gaussian trước `tanh`, cùng mặt nạ kênh điều khiển. [Bài báo PPO](https://arxiv.org/abs/1707.06347)
3. `ppo_update()` xáo minibatch, chạy backward, chặn chuẩn gradient rồi gọi Adam. Sau epoch cuối, hàm tính lại tỉ số toàn batch để ghi clip fraction và KL xấp xỉ, đồng thời đo độ dịch chuyển trọng số từ trước đến sau update. [Mã vòng train](../rl/ppo_trainer.py)

## Kết quả và cách đọc

| Update | Tổng bước | Reward TB mỗi bước | `param_delta_norm` | `clip_fraction` | `approx_kl` | `saturation_masked_frac` | `effective_action_diff` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 256 | -0.00093 | 0.07542 | 23.05% | 0.01407 | 47.82% | 0.02848 |
| 2 | 512 | -0.00353 | 0.07780 | 10.16% | 0.00791 | 41.54% | 0.03175 |
| 3 | 768 | -0.14153 | 0.33769 | 6.64% | 0.00569 | 34.08% | 0.03558 |
| 4 | 1.024 | -0.07604 | 0.29520 | 3.13% | 0.00347 | 37.77% | 0.03348 |

- **Trọng số thay đổi ở cả bốn update.** `param_delta_norm` đo độ dịch chuyển L2 của toàn bộ tham số, gồm encoder, actor, critic và độ lệch chuẩn. `clip_fraction` đếm tỷ lệ transition có tỉ số ngoài khoảng `[0.8, 1.2]`. `approx_kl` ước lượng mức dịch chuyển phân phối từ policy cũ sang policy mới. Trong lượt này, clip fraction cao nhất là **23.05%**.
- **Biên hành động ảnh hưởng đáng kể đến lệnh thực tế.** Từ **34.08% đến 47.82%** kênh VAV có yêu cầu hiệu chỉnh bị chặn hoàn toàn vì lệnh PID đã ở biên và residual đẩy xa hơn. `effective_action_diff` là trung bình `|lệnh cuối − lệnh PID|` trên toàn bộ kênh VAV khả dụng. Giá trị từ **0.02848 đến 0.03558** cho thấy wrapper vẫn sửa được một phần lệnh sau khi chặn.
- **Các update đi qua những khung giờ mô phỏng khác nhau.** Từ update 2 đến 3, reward Fairbanks đổi từ `0.0` xuống `-0.09928` và Phoenix đổi từ `-0.00706` xuống `-0.18379`. Bảng đo các rollout liên tiếp với policy đang cập nhật. Đánh giá mức cải thiện cần một lượt đối chứng chạy cùng kịch bản, khung giờ và số bước với PID nền đã khóa.

## Kiểm thử và chạy lại

**Cả 6 test đều qua** trong 40,61 giây. Bộ kiểm tra bao phủ actor và critic khi hoán vị phòng, batch trộn ba cỡ tòa, công thức log mật độ sau `tanh`, GAE khi kết thúc hoặc hết giới hạn thời gian, thống kê chặn lệnh của wrapper và so khớp PID khi hiệu chỉnh bằng 0 trên hai simulator. [Test PPO](../tests/test_per_zone_ppo.py) · [Test wrapper](../tests/test_residual_wrapper.py)

Chạy từ gốc repo bằng môi trường Python của dự án.

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s team_hvac/tests -v
& .\.venv\Scripts\python.exe -m team_hvac.rl.ppo_trainer
```

Lệnh train dùng thiết lập bên trên và ghi `team_hvac/results/day4_ppo_smoke.json`. Dùng `--output <path>` để giữ log gốc khi chạy lại.

**Ghi nhận đóng góp.** Codex triển khai actor–critic, vòng PPO + GAE và các test Ngày 4 theo yêu cầu của Hoàng. Hoàng có thể lần theo thứ tự `forward()` → `collect_rollout()` → `compute_gae()` → `ppo_update()` khi đọc và tự kiểm chứng code.
