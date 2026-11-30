# Kết quả deletion — EP16dat4

Listwise yêu cầu đủ năm biến ascites, copper, hepato, bili, albumin. Các biến phụ trợ đầy đủ nên thêm chúng không đổi số hàng giữ lại.

Toàn bộ dữ liệu gốc:

- visit: giữ 1150/1945, loại 40.87%.
- patient_mean: giữ 185/312, loại 40.71%.
- patient_all_visits: giữ 150/312, loại 51.92%.

Pairwise tính riêng từng cặp Pearson; xem visit_pairs.csv và patient_mean_pairs.csv. Mỗi cặp có cỡ mẫu riêng. Pairwise không tạo một bảng đầy đủ và ma trận tương quan không nhất thiết bán xác định dương. Patient_mean lấy trung bình phần quan sát; với nhị phân, đó là tỷ lệ quan sát dương. Hai mức bệnh nhân là hai phân tích khác nhau. Các lần khám cùng bệnh nhân có phụ thuộc; không diễn giải p-value độc lập từ Pearson.

Deletion không dự đoán ô thiếu: RMSE/NRMSE/MCR tại ô che là không áp dụng, không ghi bằng 0. Bảng summary có thêm kết quả trên 90 mặt nạ test dùng chung với imputation khi đã chạy benchmark.
