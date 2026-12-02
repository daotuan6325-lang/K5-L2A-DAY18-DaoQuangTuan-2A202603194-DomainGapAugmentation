# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603194
Link fork GitHub: https://github.com/daotuan6325-lang/K5-L2A-DAY18-DaoQuangTuan-2A202603194-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU NVIDIA T4 (mỗi lượt 400 bước train mất khoảng 80–130 giây).

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test (24 ảnh) | 112 | 27 | 129 | 3 | 7 | 11 |
| train (30 ảnh) | 148 | 13 | 146 | 3 | 12 | 28 |

Tôi xem từng ảnh trong `offline/label_test.html` và `offline/label_train.html`, phóng to các vùng xa đường chân trời vì phần lớn lỗi nằm ở vật nhỏ. Nhãn gán sẵn của YOLO26x có bốn kiểu lỗi lặp lại. Thứ nhất, nắp capo của chính xe gắn camera ở đáy ảnh bị gán `car`: r019, r030 trong tập test và hai box ở r064 trong tập train. Đây là lỗi nguy hiểm nhất vì nếu giữ lại, model sẽ học rằng vùng đáy ảnh luôn có ô tô. Thứ hai, người đang đi xe đạp bị gán `person` (r018, r025, r029, r031, r033, r034), trái quy tắc nên tôi xóa. Thứ ba, có box `car` đặt nhầm lên biển báo màu xanh ở r031. Thứ tư, model bỏ sót xe nhỏ hoặc bị che một phần, ví dụ chiếc xe trắng sau xe con ở r011, xe đỗ ven đường trong bóng tối ở r012, chiếc xe RV ở r016 và xe sau hàng nón giao thông ở r056; tôi vẽ thêm các box này sát phần nhìn thấy. Tôi cũng chỉnh lại các box chưa sát: r026 (person thừa khoảng trống bên trái), r027 (car thiếu phần thân dưới có bánh xe), r031 (car lấn sang đèn xe bên cạnh), r068 và hai box ở r069 trong tập train.

Trường hợp khó quyết định nhất là r011: hai người đứng trên vỉa hè (#8, #10) bị một model phụ coi là đang đi xe đạp. Phóng to thì thấy họ đang dắt chó, phần “xe” thực ra là con chó, nên tôi giữ cả hai là `person` và để box kéo xuống tới chân dù phần dưới bị con chó che. Ngược lại ở r018, người ở giữa đường bị mờ và nhìn chính diện; tôi kết luận là người đi xe đạp và xóa box, nhưng đây vẫn là quyết định không chắc chắn. Với người rất hẹp, ví dụ 8×24 pixel ở r011, tôi giữ box vì diện tích vẫn trên ngưỡng 12×12 mà lab dùng.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 67.2

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 42.0 | 65.8 | 18.1 | 78.0 |
| synth_only | 28.3 | 35.9 | 20.7 | 95.5 |

Model chỉ học ảnh mô phỏng đạt 95.5 AP50 trên 24 ảnh synth nhưng chỉ 28.3 trên 24 ảnh thật, nên domain gap là 95.5 − 28.3 = 67.2 điểm. Ở ngưỡng tin cậy 0,25, `synth_only` chỉ tìm được 32 trong 139 vật thật (recall 23.0%), còn precision vẫn khá cao (76.2%): model ít báo nhầm, nhưng không nhận ra phần lớn vật thể thật. `real_only` dù chỉ có 30 ảnh vẫn tốt hơn trên ảnh thật (42.0), nhưng lớp person rất yếu (18.1) vì tập train thật chỉ có 13 người.

Trong `results/synth_only_misses.jpg`, ảnh r028 bị bỏ sót toàn bộ 17/17 vật (13 car, 4 person). Đó là hàng xe đỗ san sát, nhỏ và che nhau ở hai bên đường. Ở r011, model chỉ tìm được chiếc xe trắng gần camera, còn bỏ sót 11/12 vật, trong đó có xe tải thùng chữ “PENSKE” và những người đi bộ nhỏ trên vỉa hè. Khác biệt rõ nhất giữa hai miền nằm ở mật độ và kích thước vật thể: ảnh CARLA thường chỉ có 0–1 xe và 1 người, đứng gần và to, trên nền màu phẳng, sắc nét. Ảnh thật Udacity thì có hàng chục xe nhỏ ở xa, bị che lẫn nhau, có ngược sáng và hơi nhòe. Ngoài ra một nửa ảnh synth là cảnh đêm, trong khi mọi ảnh thật đều chụp ban ngày.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Mọi lượt dùng 400 bước, imgsz 480, freeze 10, seed 0 (trừ `thu8s1`). Mỗi lượt chỉ đổi một yếu tố so với lượt được ghi ở cột “Từ”. Cột Δ là chênh lệch AP50 thật so với lượt đó. Bảng dưới là kết quả cuối cùng, train lại toàn bộ sau khi tôi chỉnh 6 box và lọc ảnh synth.

| Lượt | Từ | Thay đổi | Ảnh (thật+synth+aug) | AP50 thật | Δ | car | person |
|---|---|---|---|---:|---:|---:|---:|
| thu1 | real_only | +200 synth ngẫu nhiên | 30+200+0 | 51.2 | +9.2 | 66.8 | 35.7 |
| thu2 | thu1 | synth giảm còn 100 | 30+100+0 | 50.0 | −1.2 | 67.7 | 32.4 |
| thu3 | thu2 | fliplr 0.5 | 30+100+0 | 51.3 | +1.3 | 70.1 | 32.5 |
| thu4 | thu3 | lặp ảnh thật 3 lần | 90+100+0 | 55.3 | +4.0 | 69.6 | 41.0 |
| thu5 | thu4 | chỉ synth ban ngày (night 0) | 90+100+0 | 52.6 | −2.7 | 70.1 | 35.2 |
| thu6 | thu5 | hsv, translate 0.1, scale 0.5 | 90+100+0 | 59.1 | +6.5 | 68.5 | 49.7 |
| thu7 | thu6 | mosaic 1.0 | 90+100+0 | 61.5 | +2.4 | 70.6 | 52.5 |
| thu8 | thu6 | dán xe/người simulator lên bản sao ảnh thật | 90+100+30 | 63.5 | +4.4 | 71.7 | 55.2 |
| thu9 | thu6 | bản sao synth đổi phong cách hist | 90+100+100 | 58.6 | −0.5 | 73.1 | 44.1 |
| thu10 | thu9 | hist trộn 50% với ảnh gốc (style_mix) | 90+100+100 | 60.0 | +1.4 | 70.4 | 49.5 |
| thu11 | thu6 | bản sao synth nhòe chuyển động ≤ 6px | 90+100+100 | 63.0 | +3.9 | 68.2 | 57.9 |
| thu12 | thu8 | bỏ lọc night (lấy cả synth đêm) | 90+100+30 | 61.2 | −2.3 | 71.0 | 51.4 |
| thu13 | thu8 | loại 21 ảnh synth nhãn sai (synth_exclude) | 90+100+30 | 60.5 | −3.0 | 72.5 | 48.4 |
| thu8s1 | thu8 | giống thu8, seed 1 | 90+100+30 | 63.2 | −0.3 | 73.7 | 52.6 |

**Trộn synthetic (thu1, thu2).** Giả thuyết là ảnh mô phỏng bổ sung nhiều vật thể, đặc biệt là người, nên sẽ giúp ảnh thật. Thêm 200 ảnh synth ngẫu nhiên tăng AP50 từ 42.0 lên 51.2, chủ yếu nhờ lớp person (18.1 → 35.7). Giảm còn 100 ảnh cho 50.0, gần như không khác (−1.2). Tôi chọn 100 ảnh cho các lượt sau vì train nhanh hơn và để còn chỗ tăng tỉ lệ ảnh thật. Hai mức 200 và 100 là hai số lượng synthetic khác nhau được thử khi trộn với ảnh thật.

**Augmentation đơn giản (thu3, thu6).** Lật ngang không đổi ý nghĩa cảnh đường phố, nên tôi kỳ vọng nó gần như nhân đôi dữ liệu, nhưng kết quả chỉ tăng 1.3 điểm. Ở thu6 tôi bật thêm đổi màu HSV, dịch và thu phóng (giá trị mặc định của Ultralytics), với giả thuyết là ảnh synth có màu sắc và cỡ vật khác hẳn ảnh thật. Đây là bước tăng lớn trong quá trình (+6.5, lên 59.1), riêng person tăng từ 35.2 lên 49.7. Trong `results/thu6_batch.jpg`, ảnh bị đổi sáng tối và thu nhỏ nhưng xe và người vẫn nhận ra được, box vẫn ôm sát vật, nên tôi giữ bộ augmentation này làm nền cho các lượt sau.

**Tỉ lệ ảnh thật và lọc synth (thu4, thu5, thu12).** Lặp 30 ảnh thật 3 lần để ảnh thật không bị synth lấn át giúp tăng 4.0 điểm (person 32.5 → 41.0). Sau đó tôi lọc chỉ lấy synth ban ngày (224 ảnh thỏa điều kiện, lấy 100), vì ảnh thật đều chụp ban ngày; kết quả lại giảm 2.7. Tôi chưa bỏ bộ lọc này mà kiểm lại sau khi đã có augmentation màu, vì ở thu5 model chưa có augmentation nào ngoài lật ngang, nên ảnh đêm có thể đang đóng vai trò đa dạng hóa ánh sáng. thu12 kiểm lại đúng điều này: trên nền thu8, đưa ảnh đêm trở lại làm giảm 2.3 điểm (63.5 → 61.2). Như vậy khi đã có augmentation màu, lọc synth ban ngày là có ích, còn mức giảm ở thu5 có thể do thiếu augmentation hoặc do dao động giữa các nhóm ảnh synth được chọn.

**Augmentation nâng cao (thu7–thu11).** Mosaic (thu7) tăng 2.4 điểm, dù lab tắt mosaic ở 4 epoch cuối (`close_mosaic`) trong khi lượt này chỉ có 17 epoch. Dán vật thể (thu8) là thay đổi có ích nhất trong nhóm này (+4.4, lên 63.5): tôi tạo 1 bản sao cho mỗi ảnh thật train và dán 1–4 xe và 0–2 người cắt từ simulator ở cỡ nhỏ, đúng chỗ ảnh thật thiếu. Trong `results/thu8_augmented.jpg`, vật được dán đúng đường chân trời và box sát vật. Tuy vậy khi soát bản sao `datasets/thu8/images/r055_c1.jpg`, tôi thấy một xe nhỏ bị dán đè lên cửa chiếc SUV gần camera và vẫn được gán box `car`, vì code chỉ chặn khi vật dán che quá 30% vật đã có; box của chiếc SUV lớn nên vật dán nhỏ không bị chặn. Đổi phong cách bằng histogram (thu9) gần như không đổi (−0.5). Khi soát ảnh, tôi thấy mặt đường phẳng của CARLA bị nhiễu hạt và loang màu xanh, vì phân bố màu bị kéo giãn mạnh. Tôi sửa `scripts/augment.py`, thêm khóa `offline.style_mix` để trộn ảnh đã đổi phong cách với ảnh gốc; thu10 dùng `style_mix` 0.5 cho ảnh sạch hơn và tăng 1.4 điểm so với thu9. Tôi cũng thêm khóa `offline.motion_blur` vào `scripts/augment.py`, vì ảnh dashcam thật mềm và nhòe hơn ảnh CARLA. Khi soát ảnh, mức 12px làm người nhỏ gần như biến mất, nên thu11 dùng tối đa 6px. thu11 đạt 63.0, hơn thu6 3.9 điểm và cao nhất ở lớp person (57.9). So với thu9 và thu10 có cùng cấu trúc 90+100+100, nhòe chuyển động tốt hơn đổi phong cách 3.0–4.4 điểm. Hai khóa mới chỉ chạy khi được bật; khi không bật, các cấu hình khác tạo ra ảnh giống hệt bản `augment.py` gốc.

**Lọc ảnh synth bằng mắt (thu13).** Tôi xem 224 ảnh synth ban ngày trong lưới ảnh có vẽ box và thấy ảnh synth cũng có lỗi nhãn: nắp capo của xe gắn camera bị gán `car` (mix-s-04-0023, train-s-03-0054) và box dải mỏng cho xe khuất gần hết sau xe buýt (m045, train-s-03-0011). Tôi rà thêm các box tương tự trong ảnh đêm và đưa 21 ảnh vào `experiments/synth_exclude.txt`. Giả thuyết là nhãn sạch hơn sẽ giúp model không học nhận bánh xe buýt thành ô tô. Tuy vậy thu13 chỉ thay 5 trong 100 ảnh synth của thu8 và cho 60.5, thấp hơn thu8 3.0 điểm. Thay đổi quá nhỏ nên tôi xem kết quả này là dao động ngẫu nhiên, không phải bằng chứng rằng lọc nhãn làm hại; tôi giữ thu8 làm cấu hình chọn.

**Kiểm độ ổn định (thu8s1).** Vì thu8 tốt nhất, tôi chạy lại đúng cấu hình đó với seed 1. Seed 1 chọn nhóm 100 ảnh synth khác, chỉ 48 ảnh trùng với seed 0. Kết quả đạt 63.2, chỉ lệch 0.3 điểm so với seed 0, và tổng số vật bị bỏ sót còn ít hơn (45 so với 52). Mức cải thiện của thu8 vì vậy ổn định theo seed, dù từng lớp vẫn dao động: car 71.7 → 73.7, person 55.2 → 52.6.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 42.0 | 65.8 | 18.1 | 50.4 | 70.0 | 78.0 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 28.3 | 35.9 | 20.7 | 23.0 | 76.2 | 95.5 |
| thu8 | 90+100+30 | 400 | 480 | 10 | 63.5 | 71.7 | 55.2 | 61.9 | 78.2 | 100.0 |
| thu8s1 | 90+100+30 | 400 | 480 | 10 | 63.2 | 73.7 | 52.6 | 66.9 | 75.0 | 100.0 |
| thu11 | 90+100+100 | 400 | 480 | 10 | 63.0 | 68.2 | 57.9 | 57.6 | 78.4 | 99.8 |
| thu7 | 90+100+0 | 400 | 480 | 10 | 61.5 | 70.6 | 52.5 | 53.2 | 79.6 | 100.0 |
| thu12 | 90+100+30 | 400 | 480 | 10 | 61.2 | 71.0 | 51.4 | 61.2 | 74.6 | 100.0 |
| thu13 | 90+100+30 | 400 | 480 | 10 | 60.5 | 72.5 | 48.4 | 61.9 | 72.9 | 100.0 |
| thu10 | 90+100+100 | 400 | 480 | 10 | 60.0 | 70.4 | 49.5 | 56.1 | 77.2 | 100.0 |
| thu6 | 90+100+0 | 400 | 480 | 10 | 59.1 | 68.5 | 49.7 | 55.4 | 73.3 | 100.0 |
| thu9 | 90+100+100 | 400 | 480 | 10 | 58.6 | 73.1 | 44.1 | 61.9 | 76.8 | 99.8 |
| thu4 | 90+100+0 | 400 | 480 | 10 | 55.3 | 69.6 | 41.0 | 59.0 | 70.7 | 99.8 |
| thu5 | 90+100+0 | 400 | 480 | 10 | 52.6 | 70.1 | 35.2 | 55.4 | 72.6 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 51.3 | 70.1 | 32.5 | 52.5 | 73.7 | 99.3 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 51.2 | 66.8 | 35.7 | 52.5 | 77.7 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 50.0 | 67.7 | 32.4 | 52.5 | 76.8 | 100.0 |

Cấu hình đã chọn: thu8

Tôi chọn `thu8` (seed 0): 30 ảnh thật lặp 3 lần, 100 ảnh synth ban ngày, lật ngang cùng HSV, dịch và thu phóng, và 30 bản sao ảnh thật có dán xe và người từ simulator. Cấu hình này đạt AP50 63.5 trên 24 ảnh thật, hơn `real_only` (42.0) 21.5 điểm. Mức tăng ở lớp person lớn nhất (18.1 → 55.2); lớp car tăng từ 65.8 lên 71.7. Chạy lại với seed 1 cho 63.2, nên trung bình hai seed là 63.35, hơn `real_only` khoảng 21.4 điểm. Số vật tìm được ở ngưỡng 0,25 tăng từ 70 lên 86 trên tổng 139. Những thay đổi đóng góp rõ nhất là trộn synth (+9.2 ở thu1), augmentation màu và hình học (+6.5 ở thu6), dán vật thể nhỏ lên ảnh thật (+4.4 ở thu8) và lặp ảnh thật (+4.0 ở thu4). Nhòe chuyển động trên bản sao synth (thu11, 63.0) gần bằng thu8 và là hướng đáng thử kết hợp tiếp.

Bằng chứng này có giới hạn. Thứ nhất, tôi chọn cấu hình bằng chính 24 ảnh `test_real` sau 16 lượt so sánh, nên con số 63.5 có xu hướng lạc quan: cấu hình thắng một phần có thể nhờ hợp ngẫu nhiên với 24 ảnh này, và kết quả trên tập chấm riêng của Coach có thể thấp hơn. Thứ hai, kết quả dao động nhiều hơn các chênh lệch tôi đang so. Tôi đã train toàn bộ một lần trước khi chỉnh 6 box và lọc synth; giữa hai lần, kết luận của vài lượt đảo chiều. Lặp ảnh thật (thu4) từ −2.5 thành +4.0. Nhòe chuyển động (thu11) từ kém thu6 2.5 điểm thành hơn thu6 3.9 điểm. Riêng thu8 vẫn dẫn đầu ở cả hai lần (62.8 rồi 63.5). Vì vậy tôi chỉ tin các chênh lệch lớn, như mọi cấu hình kết hợp đều hơn `real_only` trên 15 điểm, còn chênh lệch dưới khoảng 4 điểm (thu7, thu11, thu12, thu13 so với thu8) chưa đủ để kết luận. Thứ ba, lớp person chỉ có 27 box nên chỉ cần tìm thêm hay bỏ sót vài người là AP50 person đổi nhiều điểm, và AP50 synth đã gần 100 với mọi lượt có ảnh synth nên không còn dùng để phân biệt các lượt. Để kết luận chắc hơn, cần chạy nhiều seed cho các cấu hình dẫn đầu và đánh giá trên một tập ảnh thật không dùng để chọn cấu hình.
