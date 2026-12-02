# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603194
Link fork GitHub: https://github.com/daotuan6325-lang/K5-L2A-DAY18-DaoQuangTuan-2A202603194-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU NVIDIA T4 (mỗi lượt 400 bước train mất khoảng 100–120 giây).

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test (24 ảnh) | 112 | 27 | 132 | 0 | 7 | 11 |
| train (30 ảnh) | 148 | 13 | 149 | 0 | 12 | 28 |

Tôi xem từng ảnh trong `offline/label_test.html` và `offline/label_train.html`, phóng to các vùng xa đường chân trời vì phần lớn lỗi nằm ở vật nhỏ. Nhãn gán sẵn của YOLO26x có bốn kiểu lỗi lặp lại. Thứ nhất, nắp capo của chính xe gắn camera ở đáy ảnh bị gán `car`: r019, r030 trong tập test và hai box ở r064 trong tập train. Đây là lỗi nguy hiểm nhất vì nếu giữ lại, model sẽ học rằng vùng đáy ảnh luôn có ô tô. Thứ hai, người đang đi xe đạp bị gán `person` (r018, r025, r029, r031, r033, r034), trái quy tắc nên tôi xóa. Thứ ba, có box `car` đặt nhầm lên biển báo màu xanh ở r031. Thứ tư, model bỏ sót xe nhỏ hoặc bị che một phần, ví dụ chiếc xe trắng sau xe con ở r011, xe đỗ ven đường trong bóng tối ở r012, chiếc xe RV ở r016 và xe sau hàng nón giao thông ở r056; tôi vẽ thêm các box này sát phần nhìn thấy.

Trường hợp khó quyết định nhất là r011: hai người đứng trên vỉa hè (#8, #10) bị một model phụ coi là đang đi xe đạp. Phóng to thì thấy họ đang dắt chó, phần “xe” thực ra là con chó, nên tôi giữ cả hai là `person`. Ngược lại ở r018, người ở giữa đường bị mờ và nhìn chính diện; tôi kết luận là người đi xe đạp và xóa box, nhưng đây vẫn là quyết định không chắc chắn. Với người rất hẹp, ví dụ 8×24 pixel ở r011, tôi giữ box vì diện tích vẫn trên ngưỡng 12×12 mà lab dùng.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 67.4

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 38.2 | 61.2 | 15.2 | 77.7 |
| synth_only | 28.1 | 37.6 | 18.6 | 95.5 |

Model chỉ học ảnh mô phỏng đạt 95.5 AP50 trên 24 ảnh synth nhưng chỉ 28.1 trên 24 ảnh thật, nên domain gap là 95.5 − 28.1 = 67.4 điểm. Ở ngưỡng tin cậy 0,25, `synth_only` chỉ tìm được 33 trong 139 vật thật (recall 23.7%), còn precision vẫn khá cao (78.6%): model ít báo nhầm, nhưng không nhận ra phần lớn vật thể thật. `real_only` dù chỉ có 30 ảnh vẫn tốt hơn trên ảnh thật (38.2), nhưng lớp person rất yếu (15.2) vì tập train thật chỉ có 13 người.

Trong `results/synth_only_misses.jpg`, ảnh r028 bị bỏ sót toàn bộ 17/17 vật (13 car, 4 person). Đó là hàng xe đỗ san sát, nhỏ và che nhau ở hai bên đường. Ở r011, model chỉ tìm được chiếc xe trắng gần camera, còn bỏ sót 11/12 vật, trong đó có xe tải thùng chữ “PENSKE” và những người đi bộ nhỏ trên vỉa hè. Khác biệt rõ nhất giữa hai miền nằm ở mật độ và kích thước vật thể: ảnh CARLA thường chỉ có 0–1 xe và 1 người, đứng gần và to, trên nền màu phẳng, sắc nét. Ảnh thật Udacity thì có hàng chục xe nhỏ ở xa, bị che lẫn nhau, có ngược sáng và hơi nhòe. Ngoài ra một nửa ảnh synth là cảnh đêm, trong khi mọi ảnh thật đều chụp ban ngày.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Mọi lượt dùng 400 bước, imgsz 480, freeze 10, seed 0 (trừ `thu8s1`). Mỗi lượt chỉ đổi một yếu tố so với lượt được ghi ở cột “Từ”. Cột Δ là chênh lệch AP50 thật so với lượt đó.

| Lượt | Từ | Thay đổi | Ảnh (thật+synth+aug) | AP50 thật | Δ | car | person |
|---|---|---|---|---:|---:|---:|---:|
| thu1 | real_only | +200 synth ngẫu nhiên | 30+200+0 | 46.5 | +8.3 | 68.6 | 24.4 |
| thu2 | thu1 | synth giảm còn 100 | 30+100+0 | 48.6 | +2.1 | 67.4 | 29.7 |
| thu3 | thu2 | fliplr 0.5 | 30+100+0 | 53.8 | +5.2 | 71.7 | 35.9 |
| thu4 | thu3 | lặp ảnh thật 3 lần | 90+100+0 | 51.3 | −2.5 | 68.1 | 34.6 |
| thu5 | thu4 | chỉ synth ban ngày (night 0) | 90+100+0 | 45.7 | −5.6 | 65.9 | 25.4 |
| thu6 | thu5 | hsv, translate 0.1, scale 0.5 | 90+100+0 | 60.1 | +14.4 | 70.9 | 49.2 |
| thu7 | thu6 | mosaic 1.0 | 90+100+0 | 60.2 | +0.1 | 69.9 | 50.6 |
| thu8 | thu6 | dán xe/người simulator lên bản sao ảnh thật | 90+100+30 | 62.8 | +2.7 | 69.1 | 56.4 |
| thu9 | thu6 | bản sao synth đổi phong cách hist | 90+100+100 | 56.3 | −3.8 | 67.2 | 45.4 |
| thu10 | thu9 | hist trộn 50% với ảnh gốc (style_mix) | 90+100+100 | 57.3 | +1.0 | 69.3 | 45.4 |
| thu11 | thu6 | bản sao synth nhòe chuyển động ≤ 6px | 90+100+100 | 57.6 | −2.5 | 67.5 | 47.7 |
| thu12 | thu8 | bỏ lọc night (lấy cả synth đêm) | 90+100+30 | 59.6 | −3.2 | 71.8 | 47.5 |
| thu8s1 | thu8 | giống thu8, seed 1 | 90+100+30 | 61.4 | −1.4 | 74.7 | 48.0 |

**Trộn synthetic (thu1, thu2).** Giả thuyết là ảnh mô phỏng bổ sung nhiều vật thể nên sẽ giúp ảnh thật. Thêm 200 ảnh synth ngẫu nhiên tăng AP50 từ 38.2 lên 46.5, chủ yếu nhờ lớp person (15.2 → 24.4). Giảm còn 100 ảnh lại tốt hơn (48.6), nên tôi giữ 100 ảnh: khi synth gấp gần 7 lần ảnh thật, model học theo phân bố mô phỏng nhiều hơn phân bố thật. Hai mức 200 và 100 là hai số lượng synthetic khác nhau được thử khi trộn với ảnh thật.

**Augmentation đơn giản (thu3, thu6).** Lật ngang không đổi ý nghĩa cảnh đường phố, nên tôi kỳ vọng nó gần như nhân đôi dữ liệu. Kết quả tăng 5.2 điểm, và person tăng từ 29.7 lên 35.9. Ở thu6 tôi bật thêm đổi màu HSV, dịch và thu phóng (giá trị mặc định của Ultralytics), với giả thuyết là ảnh synth có màu sắc và cỡ vật khác hẳn ảnh thật. Đây là bước tăng lớn nhất trong toàn bộ quá trình (+14.4, lên 60.1). Trong `results/thu6_batch.jpg`, nhiều ảnh bị thu nhỏ và dịch vào giữa khung có viền xám (m060, r052), một số bị ám màu xanh (r060). Xe ở xa trong r057 và r052 trở nên rất nhỏ, gần với cỡ xe xa trong ảnh test. Box vẫn ôm sát vật sau biến đổi, nên tôi giữ bộ augmentation này làm nền cho các lượt sau.

**Hai lượt đi ngược giả thuyết (thu4, thu5).** Tôi lặp ảnh thật 3 lần để ảnh thật không bị synth lấn át, nhưng AP50 giảm 2.5. Sau đó tôi lọc chỉ lấy synth ban ngày (224 ảnh thỏa điều kiện, lấy 100), vì ảnh thật đều chụp ban ngày; kết quả còn giảm thêm 5.6. Tôi chưa bỏ hai thay đổi này mà giữ lại để kiểm tra lại sau khi đã có augmentation màu. Lý do là ở thu5 model chưa có augmentation nào ngoài lật ngang, nên ảnh đêm có thể đang đóng vai trò đa dạng hóa ánh sáng. thu12 kiểm lại đúng điều này: trên nền thu8, đưa ảnh đêm trở lại làm giảm 3.2 điểm (62.8 → 59.6). Như vậy khi đã có augmentation màu, lọc synth ban ngày là có ích, và mức giảm ở thu5 nhiều khả năng do thiếu augmentation hoặc do dao động giữa các nhóm ảnh synth được chọn.

**Augmentation nâng cao (thu7–thu11).** Mosaic (thu7) gần như không đổi kết quả (+0.1). Một lý do là lab tắt mosaic ở 4 epoch cuối (`close_mosaic`), trong khi lượt này chỉ có 17 epoch. Dán vật thể (thu8) là thay đổi có ích nhất trong nhóm này: tôi tạo 1 bản sao cho mỗi ảnh thật train và dán 1–4 xe và 0–2 người cắt từ simulator ở cỡ nhỏ, đúng chỗ ảnh thật thiếu (person tăng từ 49.2 lên 56.4). Trong `results/thu8_augmented.jpg`, vật được dán đúng đường chân trời và box sát vật. Tuy vậy khi soát tôi thấy một xe nhỏ bị dán đè lên thân chiếc SUV gần camera, vì code chỉ chặn khi vật dán che quá 30% vật đã có. Đổi phong cách bằng histogram (thu9) làm giảm 3.8 điểm. Khi soát ảnh, tôi thấy mặt đường phẳng của CARLA bị nhiễu hạt và loang màu xanh, vì phân bố màu bị kéo giãn mạnh. Tôi sửa `scripts/augment.py`, thêm khóa `offline.style_mix` để trộn ảnh đã đổi phong cách với ảnh gốc. thu10 dùng `style_mix` 0.5 cho ảnh sạch hơn và tăng 1.0 điểm so với thu9, nhưng vẫn kém thu6. Tôi cũng thêm khóa `offline.motion_blur` vào `scripts/augment.py`, vì ảnh dashcam thật mềm và nhòe hơn ảnh CARLA. Khi soát ảnh, mức 12px làm người nhỏ gần như biến mất, nên thu11 dùng tối đa 6px. Kết quả 57.6, ngang với thu9 và thu10. Cả ba cách thêm 100 bản sao synth (hist, hist trộn, nhòe) đều kém thu6 khoảng 2.5–3.8 điểm. Tôi kết luận rằng thêm bản sao synth làm loãng tỉ lệ ảnh thật trong mỗi batch, nên không chọn hướng này. Hai khóa mới chỉ chạy khi được bật; khi không bật, các cấu hình khác tạo ra ảnh giống hệt bản `augment.py` gốc.

**Kiểm độ ổn định (thu8s1).** Vì thu8 tốt nhất, tôi chạy lại đúng cấu hình đó với seed 1. Seed 1 chọn nhóm 100 ảnh synth khác, chỉ 48 ảnh trùng với seed 0. Kết quả đạt 61.4, chỉ lệch 1.4 điểm so với seed 0, nên mức cải thiện của thu8 không phải do may mắn. Tuy vậy từng lớp dao động mạnh hơn: person giảm từ 56.4 xuống 48.0, còn car tăng từ 69.1 lên 74.7.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 38.2 | 61.2 | 15.2 | 50.4 | 70.0 | 77.7 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 28.1 | 37.6 | 18.6 | 23.7 | 78.6 | 95.5 |
| thu8 | 90+100+30 | 400 | 480 | 10 | 62.8 | 69.1 | 56.4 | 61.2 | 74.6 | 100.0 |
| thu8s1 | 90+100+30 | 400 | 480 | 10 | 61.4 | 74.7 | 48.0 | 64.7 | 75.0 | 100.0 |
| thu7 | 90+100+0 | 400 | 480 | 10 | 60.2 | 69.9 | 50.6 | 54.7 | 79.2 | 100.0 |
| thu6 | 90+100+0 | 400 | 480 | 10 | 60.1 | 70.9 | 49.2 | 59.0 | 77.4 | 100.0 |
| thu12 | 90+100+30 | 400 | 480 | 10 | 59.6 | 71.8 | 47.5 | 60.4 | 70.6 | 100.0 |
| thu11 | 90+100+100 | 400 | 480 | 10 | 57.6 | 67.5 | 47.7 | 52.5 | 76.8 | 100.0 |
| thu10 | 90+100+100 | 400 | 480 | 10 | 57.3 | 69.3 | 45.4 | 56.1 | 75.7 | 100.0 |
| thu9 | 90+100+100 | 400 | 480 | 10 | 56.3 | 67.2 | 45.4 | 57.6 | 74.1 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 53.8 | 71.7 | 35.9 | 56.8 | 75.2 | 97.9 |
| thu4 | 90+100+0 | 400 | 480 | 10 | 51.3 | 68.1 | 34.6 | 54.0 | 68.8 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 48.6 | 67.4 | 29.7 | 54.7 | 70.4 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 46.5 | 68.6 | 24.4 | 49.6 | 73.4 | 100.0 |
| thu5 | 90+100+0 | 400 | 480 | 10 | 45.7 | 65.9 | 25.4 | 54.7 | 71.0 | 99.8 |

Cấu hình đã chọn: thu8

Tôi chọn `thu8` (seed 0): 30 ảnh thật lặp 3 lần, 100 ảnh synth ban ngày, lật ngang cùng HSV, dịch và thu phóng, và 30 bản sao ảnh thật có dán xe và người từ simulator. Cấu hình này đạt AP50 62.8 trên 24 ảnh thật, hơn `real_only` (38.2) 24.6 điểm. Mức tăng ở lớp person lớn nhất (15.2 → 56.4); lớp car tăng từ 61.2 lên 69.1. Chạy lại với seed 1 cho 61.4, nên trung bình hai seed là 62.1, hơn `real_only` 23.9 điểm. Tổng số vật bị bỏ sót ở ngưỡng 0,25 giảm từ 69 (`real_only`) xuống 53. Ba yếu tố đóng góp nhiều nhất theo thứ tự là augmentation màu và hình học (+14.4 ở thu6), trộn synth ở tỉ lệ vừa phải (+8.3 đến +10.4) và lật ngang (+5.2). Dán vật thể nhỏ lên ảnh thật thêm 2.7 điểm, còn đổi phong cách và nhòe chuyển động trên bản sao synth không giúp ích.

Bằng chứng này có giới hạn. Thứ nhất, tôi chọn cấu hình bằng chính 24 ảnh `test_real` sau 15 lượt so sánh, nên con số 62.8 có xu hướng lạc quan: cấu hình thắng một phần có thể nhờ hợp ngẫu nhiên với 24 ảnh này, và kết quả trên tập chấm riêng của Coach có thể thấp hơn. Thứ hai, tập này nhỏ, đặc biệt lớp person chỉ có 27 box, nên chỉ cần tìm thêm hay bỏ sót vài người là AP50 person đổi nhiều điểm. Hai seed của thu8 đã cho thấy person lệch 8.4 điểm, vì vậy các chênh lệch dưới khoảng 3 điểm (thu6 so với thu7, hay thu9, thu10, thu11 với nhau) chưa đủ để kết luận cách nào tốt hơn. Thứ ba, ngoài thu8, mỗi cấu hình chỉ chạy một seed, và AP50 synth đã gần 100 với mọi lượt có ảnh synth nên không còn dùng để phân biệt các lượt. Để kết luận chắc hơn, cần chạy nhiều seed cho các cấu hình dẫn đầu và đánh giá trên một tập ảnh thật không dùng để chọn cấu hình.
