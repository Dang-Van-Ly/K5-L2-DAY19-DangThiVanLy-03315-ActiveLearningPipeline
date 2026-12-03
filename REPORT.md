# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` ở cả ba vòng.
- **Số ảnh test và số box theo từng lớp** Bộ test gồm 30 ảnh với 72 box `car`, 7 box `truck` và 8 box `pedestrian`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Tôi giữ danh sách 20 ảnh do `init --seed 42` tạo để bộ ảnh huấn luyện ban đầu có ảnh từ nhiều đoạn ghi.
- **Quy ước tôi tự thêm khi gán nhãn** `N/A`. Các trường hợp đã ghi nhận được xử lý theo guideline của bài.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.680 | 0.755 | 0.851 | 0.800 | 0.862 | 0.364 | 0.813 |
| round0 | 20 | 0.606 | 0.805 | 0.759 | 0.781 | 0.896 | 0.518 | 0.404 |
| round1 | 35 | 0.688 | 0.839 | 0.839 | 0.839 | 0.932 | 0.586 | 0.547 |
| round2 | 50 | 0.757 | 0.806 | 0.862 | 0.833 | 0.905 | 0.592 | 0.776 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 44 / 1 / 6 / 4 / 12 | `d19_191.jpg` (độ bất định 0,9101). Rơ-moóc khung lưới che xe kéo, còn các xe ở xa nằm cạnh vùng sáng gắt. Những chi tiết này có thể làm đường viền xe khó nhận ra. |
| round2 | 15/15 | 39 / 0 / 0 / 7 / 2 | `d19_015.jpg` (độ bất định 0,8687). Người đi bộ ở vỉa hè bên phải khá nhỏ, còn phần dưới của chiếc xe bên trái nằm trong bóng râm. Các vùng tối và vật thể nhỏ có thể làm dự đoán kém chắc chắn. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** mAP50 giảm từ 0,680 ở baseline xuống 0,606 ở vòng 0, rồi tăng lên 0,688 ở vòng 1 và 0,757 ở vòng 2. So với baseline, AP50 vòng 2 tăng từ 0,862 lên 0,905 với `car` và từ 0,364 lên 0,592 với `truck`. AP50 của `pedestrian` phục hồi từ 0,404 ở vòng 0 lên 0,776 ở vòng 2, vẫn thấp hơn mức 0,813 của baseline.
- `truck` cải thiện nhiều nhất so với baseline (+0,228 AP50) và vẫn có AP50 thấp nhất ở vòng 2 (0,592). Tập train tích lũy có 9 box `truck` so với 114 box `car`. Việc có ít ví dụ xe tải và kiểu thùng xe có thể góp phần khiến model còn nhầm lớp. Bộ test cũng chỉ có 7 box `truck`, nên vài dự đoán sai có thể ảnh hưởng đáng kể đến điểm lớp này.
- **Lỗi theo ID ảnh** Ở `d19_035.jpg`, vòng 2 bỏ sót chiếc `car` trắng ở xa, với box nhãn chỉ cao 16 px. Kích thước nhỏ có thể khiến model khó phát hiện. Ở `d19_070.jpg`, model dự đoán chiếc pickup có thùng dụng cụ ở mép phải là `car` với confidence 0,6472, trong khi nhãn test là `truck`. Box dự đoán khớp vị trí với IoU khoảng 0,95. Model có thể dựa vào dáng cabin pickup và bỏ qua các ngăn dụng cụ phía sau.
- Ở vòng 0, tôi dùng seed 42 để lấy ảnh từ nhiều đoạn ghi. Ở vòng 1 và vòng 2, model ưu tiên ảnh có dự đoán kém chắc chắn. Chẳng hạn, `d19_191.jpg` có rơ-moóc che xe kéo, còn `d19_015.jpg` có người đi bộ nhỏ và xe nằm một phần trong bóng râm. Các vòng sau vì vậy đưa vào tập train những cảnh mà model đang gặp khó khăn.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- **Giới hạn của bộ test** Bộ test chỉ có 30 ảnh từ ba đoạn ghi. Các ảnh cùng đoạn có thể lặp lại bối cảnh và điều kiện ánh sáng, nên mAP50 vòng 2 là kết quả trên bộ test này. Cần thêm ảnh từ những đoạn ghi và điều kiện khác để đánh giá khả năng áp dụng rộng hơn. Bộ test có 7 box `truck` và 8 box `pedestrian`, nên vài dự đoán sai có thể ảnh hưởng đáng kể đến AP50 của hai lớp đó.
- **Điểm dừng và kế hoạch nếu có thêm hai giờ** Tôi dừng ở vòng 2 vì đã hoàn thành các vòng bắt buộc của bài. Nếu có thêm hai giờ, tôi sẽ duyệt danh sách ảnh model chọn cho vòng 3 và chú ý các xe có thùng chuyên dụng, người đi bộ ở xa hoặc trong bóng râm. Tôi sẽ giữ nguyên trọng số khởi tạo, cấu hình train và bộ test đã chốt, rồi so AP50 từng lớp với vòng 2.
