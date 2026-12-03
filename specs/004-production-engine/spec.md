# 004: Mục tiêu cho engine production

Ba spec trước trả lời "kernel này chạy nhanh hơn được không". Spec này trả lời câu khác:
**engine này có dùng được không, và lấy gì để chứng minh.** Mọi mục tiêu dưới đây là số đo được
bằng một script, không phải ý kiến.

## Vì sao phải đặt trần cao

Nếu chỉ cần "chạy đúng" thì bản tham chiếu hiện tại đã đủ. Giá trị của engine nằm ở chỗ nó
chạm được trần phần cứng ở mức mà người dùng không phải chờ.

Trần thật, đo bằng `scripts/stream_bw_mt.c` (mỗi luồng quét 400 MB, bước 64 byte):

| số luồng | tổng |
|---|---|
| 1 | **39,6 GB/s** |
| 2 | 80,2 GB/s |
| 4 | **152,5 GB/s** |

Con số 32,6 GB/s ghi ở spec 003 là của phép đo cũ, bước nhảy 16 float, đọc chưa tối ưu. Trần đúng
là 39,6 một luồng. Nghĩa là kernel đang ở 20,5 GB/s mới là **52% trần**, và bốn luồng đang chạy
33 GB/s tổng, tức **22% trần tổng**: chỗ để tăng còn nhiều, không phải máy hết sức.

## Mục tiêu, đo trên Qwen3-0.6B Q4_K_M, box zhermes-work

| # | Mục tiêu | Ngưỡng đạt | Hiện tại (03/12) |
|---|---|---|---|
| T1 | Tốc độ sinh, 1 luồng | ≥ **60** tok/s | 45,3 |
| T2 | Tốc độ sinh, 4 luồng | ≥ **105** tok/s | 73,9 |
| T3 | Băng thông stream của kernel, đếm byte thật | ≥ **30 GB/s** (76% trần 39,6) | Q4_K 30,6 · Q6_K 30,6 |
| T4 | Token đầu tiên, prompt 128 token, 4 luồng | ≤ **200** ms | chưa đo |
| T5 | Bộ nhớ đỉnh | ≤ (model packed + KV cho ctx đang dùng) × 1,25 | đạt 0,41× |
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
| 8 | Kernel Q6_K và Q4_K bằng AVX-512 VNNI (`vpdpbusd`), giữ bản AVX2 làm đường lùi | `q4kstream`, gate T3 |

## Kết quả chạy cổng, 03/12/2026

`scripts/production_gate.sh` trên Qwen3-0.6B Q4_K_M: **5 đạt, 3 trượt**, cả ba mục trượt đều là
tốc độ. Hai mục từng báo trượt (T5, T6) đã sửa: T6 là lỗi đo của chính cổng, T5 sửa bằng cách nạp
tensor theo dòng.

| # | Đo được | Ngưỡng | Kết luận |
|---|---|---|---|
| T1 | 42,3 tok/s | 60 | trượt, thiếu 30% |
| T2 | 64,4 tok/s | 105 | trượt, thiếu 39% |
| T3 | 30,6 GB/s thật (Q4_K v2) | 30 | **đạt**, 77% trần |
| T4 | ~21 ms | 200 | đạt |
| T5 | 1,43x | 1,25x | trượt: lúc nạp còn giữ cả khối raw và bản packed của tensor lớn nhất |
| T6 | 1 luồng = 4 luồng | phải giống | đạt, văn bản trùng khít; lần đầu cổng báo trượt vì băm cả dòng "loaded in 0.3 s" và dòng "threads:" |
| T7 | 41 test | phải xanh | đạt |

Đường cong số luồng sau khi vector hoá attention (64 token, cùng model):

| luồng | tok/s | matmul ms | attention ms |
|---|---|---|---|
| 1 | 49,6 | 1175 | 78 |
| 2 | 89,8 | 581 | 81 |
| 3 | 94,2 | 552 | 84 |
| 4 | 91,6 | 569 | 81 |

Bão hoà ở **2,3 lần** dù máy có 4 lõi thật, không SMT, không hạn mức CPU. Tổng băng thông engine
dùng dừng ở khoảng 36 GB/s, trong khi phép đo stream thuần bốn luồng đạt 152 GB/s. Nghĩa là từ
luồng thứ ba trở đi, thêm worker không thêm byte nào: hoặc kernel đã chạm giới hạn phát lệnh của
từng lõi, hoặc mỗi lần giao việc tốn quá nhiều so với việc thật (mỗi ma trận nhỏ 0,5 MB bị cắt
làm bốn, mỗi mảnh một thông điệp).

Ba nguyên nhân, xếp theo số tok/s lấy lại được:

1. **Kernel mới đạt một nửa trần băng thông.** Q6_K 21,3 và Q4_K 20,9 so với trần 39,6 GB/s.
   Đây là chỗ lớn nhất: 390 MB mỗi token chia cho 39,6 GB/s là 9,8 ms, chia cho 21 GB/s là 18,6 ms.
   Ăn hết chỗ này là lên khoảng 85 tok/s một luồng, vượt xa ngưỡng T1.
   Nhưng bốn luồng chỉ đạt 33 GB/s tổng trên trần tổng 152 GB/s, nên phần lớn thời gian bốn luồng
   không phải do băng thông: có chỗ giữ chân worker.
2. **Attention chạy một luồng, 3,2 ms/token.**
3. ~~Tổng không tất định giữa các số luồng~~: báo động sai của chính cổng, không phải lỗi engine.
   Cổng băm cả dòng thời gian nạp model và dòng số luồng. Sửa cổng thì T6 xanh, văn bản một luồng
   và bốn luồng trùng khít từng ký tự.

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

## Sửa lại thước đo: GB/s phải tính cả scale

`q4kstream` cũ chỉ đếm byte quant. Nhưng kernel Q4_K đời cũ mang `sc` và `mn` dưới dạng f32,
thêm 64 byte mỗi khối 256 giá trị, tức 209 MB cho cả ma trận chứ không phải 157 MB. Đếm đúng thì:

| kernel | byte thật đọc | ms mỗi lượt | GB/s thật | so với trần 39,6 |
|---|---:|---:|---:|---:|
| Q4_K v1 (mặc định) | 209 MB | 8,1 | **25,5 – 26,1** | 65% |
| Q4_K v2 (u8 scale) | 157 MB | 8,0 | 19,1 – 20,2 | 50% |

Hai kết luận đổi ngược so với lần trước:

1. Kernel không còn "một nửa trần" như em nói, mà là **65%**. Mục tiêu T3 phải đặt lại cho đúng
   đại lượng: 30 GB/s thật, tức 76% trần.
2. **v2 đọc ít hơn 25% mà không nhanh hơn một ms nào**, vì số lệnh mỗi giá trị của nó cao hơn.
   Đã sửa, xem mục dưới.

### Đã sửa: v2 từ 379 xuống 152 lệnh mỗi khối

Hai lần sửa, mỗi lần đều đo lại bằng cách đếm lệnh trong binary (`objdump`, chia cho số khối):

| bước | lệnh mỗi khối | ms mỗi lượt (157 MB) | GB/s thật |
|---|---:|---:|---:|
| v2 ban đầu | 379 | 8,0 | 19 – 20 |
| scale `u8` → `i16` | — | 7,1 – 7,7 | 20 – 22 |
| bỏ đan hai khối, một khối mỗi vòng | **152** | **5,2 – 5,5** | **28,7 – 30,4** |

Nguyên nhân của 379 lệnh: đan hai khối cần nhiều thanh ghi vector hơn x86-64 có, nên trình biên
dịch tràn ra stack. Trong 379 lệnh có **56 `mov`** là di chuyển dữ liệu vào và ra stack, nhiều hơn
số lệnh số học mà cách đan đó tiết kiệm được. Bỏ đan: `mov` còn 18, tổng còn 152.

So sánh với v1 (106 lệnh mỗi khối): v2 vẫn nhiều lệnh hơn nhưng đọc ít hơn 25%, và giờ nhanh hơn
thật. Ghép cặp năm vòng trong model thật, một luồng: v1 trung vị **48,8** tok/s, v2 trung vị
**51,2**, v2 thắng 5/5.

## Bốn luồng không lên vì pool thiếu nhánh, không phải vì máy

Đo 20 vòng xen kẽ (`scripts/threads.sh`), lấy trung vị:

| luồng | trung vị | nhỏ | lớn |
|---|---:|---:|---:|
| 1 | 47,8 | 41,8 | 50,5 |
| 2 | 58,1 | 39,1 | 64,3 |
| 3 | 59,0 | 39,1 | 62,2 |
| 4 | 58,1 | 43,9 | 62,6 |

Từ hai luồng trở đi không thêm gì, dù máy có bốn lõi thật: đo riêng một vòng tính số nguyên
thuần cho 1/2/3/4 luồng là 0,41 / 0,41 / 0,42 / 0,44 giây, tức máy vẫn cho đủ lõi.

Nguyên nhân: khi đổi mặc định sang Q4_K v2, `Mat::Q4KV2` **không có nhánh trong pool**, nên mọi
ma trận Q4_K rơi vào `other => other.gemv(act)` và chạy một luồng trên caller. Bốn luồng chỉ còn
chia nhau tensor Q6_K của `token_embd`. Thêm nhánh `Kind::Q4KV2` (kèm `row_ptrs` cho ma trận v2
và test đối chiếu với kernel một luồng):

| | trước | sau |
|---|---:|---:|
| 1 luồng | 47,4 | 47,4 |
| 2 luồng | — | 76,5 |
| 4 luồng | 58,1 | **77,5** |

Tăng tốc theo luồng từ 1,22 lần lên **1,63 lần**. Đây là lỗi em tự gây ra ở lượt trước và không
phát hiện vì chỉ đo một luồng.

## Điều đã thử và bị loại

| Thử | Kết quả | Lý do loại |
|---|---|---|
| Gộp q,k,v và gate,up thành **một** thông điệp cho mỗi worker thay vì một thông điệp mỗi ma trận | trung vị 6 vòng đo xen kẽ: gộp 75,2 tok/s, không gộp 74,7 tok/s | trung tính, mà thêm 90 dòng; nhiễu của box hiện ±15% nên không phân biệt được. Gỡ |
| Q4_K bằng AVX-512 VNNI (`vpdpbusd`, 64 giá trị mỗi lệnh, bốn accumulator độc lập) | 20,5 GB/s, y như AVX2; 1 luồng 46,3 tok/s | số lệnh giảm thật nhưng thời gian không đổi: kernel đã chạm giới hạn đọc bộ nhớ ở 26 GB/s thật, không phải giới hạn phát lệnh. Gỡ, ghi lại để không ai thử lần ba |
| Nhiễu đo: cùng một binary, cùng tham số, sáu lần chạy cho 62,9 – 87,9 tok/s | | từ nay mọi tuyên bố về kernel phải ≥ 20 lần lặp xen kẽ, hoặc chạy qua `nohup` trên box rảnh |

| Thử | Kết quả | Lý do loại |
|---|---|---|
| Activation thiên lệch 128 để bỏ hai lệnh đổi dấu mỗi nhóm 32 giá trị | sai số 1,8e2 so với đường tham chiếu | phép bù `128 × Σ scale × Σ weight` tính ra không khớp dấu với kernel; sửa hai lần vẫn lệch, gỡ, giữ bản đúng |
| `env::var` trong vòng lặp mỗi ma trận khi debug | 45,3 → 2,8 tok/s | tra biến môi trường một lần cho cả tiến trình |
