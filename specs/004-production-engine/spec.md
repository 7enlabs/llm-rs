# 004: Mục tiêu cho engine production

Ba spec trước trả lời "kernel này chạy nhanh hơn được không". Spec này trả lời câu khác:
**engine này có dùng được không, và lấy gì để chứng minh.** Mọi mục tiêu dưới đây là số đo được
bằng một script, không phải ý kiến.

## Vì sao phải đặt trần cao

Nếu chỉ cần "chạy đúng" thì bản tham chiếu hiện tại đã đủ. Giá trị của engine nằm ở chỗ nó
chạm được trần phần cứng ở mức mà người dùng không phải chờ. Trần đo được trên box này là
**32,6 GB/s** một luồng (`scripts/stream_bw.c`, 400 MB). Mọi mục tiêu hiệu năng bên dưới suy ra
từ con số đó, không phải từ cảm giác.

## Mục tiêu, đo trên Qwen3-0.6B Q4_K_M, box zhermes-work

| # | Mục tiêu | Ngưỡng đạt | Hiện tại (03/12) |
|---|---|---|---|
| T1 | Tốc độ sinh, 1 luồng | ≥ **60** tok/s | 45,3 |
| T2 | Tốc độ sinh, 4 luồng | ≥ **105** tok/s | 73,9 |
| T3 | Băng thông stream của kernel | ≥ **26 GB/s** (80% trần) | 19,7 – 21,9 |
| T4 | Token đầu tiên, prompt 128 token, 4 luồng | ≤ **200** ms | chưa đo |
| T5 | Bộ nhớ đỉnh | ≤ model + 25% | chưa đo |
| T6 | Tất định | 5 lần chạy temp 0 ra cùng một chuỗi, và 1 luồng = 4 luồng | đạt |
| T7 | Chất lượng | trùng top-1 100% với đường f32 trên 256 token, sai số logits tương đối ≤ 5e-3 | đạt |

T1 và T2 đặt ở 86–90% llama.cpp đo cùng box (69,5 / 116,6), không đặt bằng llama.cpp: engine
viết để đọc được, không phải để thắng từng phần trăm.

## Hợp đồng API

Engine production phải dùng được như thư viện, không chỉ như binary bench:

- `Engine::load(path, opts)` trả `Result`, không `unwrap` trong thư viện.
- `generate(&mut self, req) -> impl Iterator<Item = Token>`: callback nhận từng token ngay khi
  sinh, để UI hiện dần; không đợi cả câu.
- `req` gồm prompt, `max_tokens`, `temperature`, `top_p`, `stop` (nhiều chuỗi), `n_threads`.
- Dừng được giữa chừng: thả iterator là dừng, KV cache trả lại.
- Không cấp phát trong đường nóng mỗi token: buffer activation và logits tái dùng.
- Lỗi tách bạch: file hỏng, thiếu tokenizer, tràn context, tham số sai.

## Việc, theo thứ tự

| # | Việc | Đo bằng |
|---|---|---|
| 1 | `scripts/production_gate.sh`: chạy T1–T7, in PASS/FAIL, exit khác 0 khi trượt | chính script |
| 2 | Giảm số lệnh mỗi giá trị của kernel Q4_K và Q6_K (đang 0,31 – 0,33 lệnh/giá trị) | `q4kstream` |
| 3 | Song song hoá phần attention, hiện 3,2 ms/token một luồng | `LLM_RS_PHASE=1` |
| 4 | API streaming + `Result`, tách binary bench khỏi thư viện | test tích hợp |
| 5 | Đo T4 (TTFT) và T5 (RSS đỉnh), gắn vào cổng | gate |
| 6 | Nạp theo khối: không giữ đồng thời raw và packed của cùng một tensor | gate T5 |
| 7 | Tất định theo số luồng: mỗi hàng một worker trọn vẹn, hoặc cộng theo thứ tự cố định | gate T6 |
| 8 | Kernel Q6_K và Q4_K bằng AVX-512 VNNI (`vpdpbusd`), giữ bản AVX2 làm đường lùi | `q4kstream`, gate T3 |

## Kết quả lần chạy cổng đầu tiên, 03/12/2026

`scripts/production_gate.sh` trên Qwen3-0.6B Q4_K_M: **4 đạt, 6 trượt**. Đây là điểm xuất phát,
không phải lỗi của cổng.

| # | Đo được | Ngưỡng | Kết luận |
|---|---|---|---|
| T1 | 42,3 tok/s | 60 | trượt, thiếu 30% |
| T2 | 64,4 tok/s | 105 | trượt, thiếu 39% |
| T3 | 20,9 – 21,3 GB/s | 26 | trượt, kernel còn 2/3 trần |
| T4 | ~21 ms | 200 | đạt |
| T5 | 1,43x | 1,25x | trượt: lúc nạp còn giữ cả khối raw và bản packed của tensor lớn nhất |
| T6 | 1 luồng khác 4 luồng | phải giống | trượt: tổng theo thứ tự khác nhau khi chia hàng, token thứ 12 lệch ở temp 0 |
| T7 | 41 test | phải xanh | đạt |

Ba nguyên nhân, xếp theo số tok/s lấy lại được:

1. **Kernel còn 2/3 trần băng thông.** Q6_K 21,3 và Q4_K 20,9 so với trần 32,6 GB/s. Đây là chỗ
   lớn nhất: 390 MB mỗi token chia cho 32,6 GB/s là 12 ms, chia cho 21 GB/s là 18,6 ms. Ăn hết
   chỗ này là lên khoảng 66 tok/s một luồng.
2. **Attention chạy một luồng, 3,2 ms/token.**
3. **Tổng không tất định giữa các số luồng**: cùng một hàng, cùng kernel, nhưng thứ tự cộng khác
   nhau ở đường gộp. Muốn tất định thì mỗi hàng phải do đúng một worker tính trọn, hoặc cộng theo
   thứ tự cố định.

## Đường tới trần: AVX-512 VNNI

Box có `avx512f`, `avx512bw`, `avx512vl`, `avx512_vnni` và `avx_vnni` (kiểm bằng
`grep -o avx512_vnni /proc/cpuinfo`). Đây là thứ thay đổi cuộc chơi, không phải tối ưu vặt:

- AVX-512 rộng 64 byte, gấp đôi AVX2, nên mỗi lệnh xử lý 64 giá trị thay vì 32.
- `vpdpbusd` cộng dồn `u8 × i8` vào i32 trong **một** lệnh. Kernel Q6_K hiện tại cần
  `maddubs` + `madd` + hai lệnh dựng vector scale cho mỗi nhóm 32 giá trị; VNNI bỏ được cả ba.

Kernel Q6_K hiện 21,3 GB/s, tức khoảng 0,31 lệnh mỗi giá trị. Với 64 byte mỗi lệnh và bỏ ba lệnh
trên mỗi nhóm, mục tiêu thực tế là 0,12 – 0,15 lệnh mỗi giá trị, tức **28 – 32 GB/s**, sát trần
32,6. Quy ra tốc độ sinh: 390 MB mỗi token ở 30 GB/s là 13 ms, cộng attention 3,2 ms, ra khoảng
**60 – 62 tok/s một luồng**, đúng ngưỡng T1.

Điều kiện để nhận: kernel mới phải qua test đối chiếu bit gần đúng (sai số tương đối ≤ 1e-4) và
sinh văn bản giống hệt bản AVX2 ở temperature 0, trước khi bật mặc định.

## Điều đã thử và bị loại

| Thử | Kết quả | Lý do loại |
|---|---|---|
| Activation thiên lệch 128 để bỏ hai lệnh đổi dấu mỗi nhóm 32 giá trị | sai số 1,8e2 so với đường tham chiếu | phép bù `128 × Σ scale × Σ weight` tính ra không khớp dấu với kernel; sửa hai lần vẫn lệch, gỡ, giữ bản đúng |
| `env::var` trong vòng lặp mỗi ma trận khi debug | 45,3 → 2,8 tok/s | tra biến môi trường một lần cho cả tiến trình |
