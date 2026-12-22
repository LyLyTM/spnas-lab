# spnas-lab

Mô phỏng chính xác quy mô nhỏ **phân bổ ngân sách tham số theo độ nhạy
điều khiển (SP-NAS)**: ba đại lượng nhận thức từ một lần quét laser —
khoảng cách tới tường trái, bề rộng đường, hướng xe — mỗi đại lượng một
mạng, chia nhau một ngân sách bộ nhớ chung; độ nhạy suy ra từ động học
phản hồi quyết định mạng nào đáng được cấp nhiều tham số hơn.

Nguồn cảm hứng: Tingan Zhu, Mier Li, Prateek Ganguli, Samarjit
Chakraborty, *Control Safety-driven Fast Neural Architecture Search*,
arXiv:2612.33580 (nộp 20/12/2026). Chỉ đọc abstract; mô hình dưới đây là
**tái dựng tường minh**, không tuyên bố tái lập thực nghiệm F1TENTH của
tác giả. Số của abstract — RMSE lệch tâm giảm 13,6–25,1% so với tìm kiếm
chung chỉ ràng buộc tổng ngân sách và 13,1–29,5% so với mạng thiết kế
tay trên 5 ngân sách, 6 đường đua held-out — được đối chiếu định lượng
ở mục 3.

## Mô hình tái dựng

Mạng `i` nhận `n_i` tham số nguyên, `Σ n_i = B`. Sai số ước lượng
`e_i(n) = a_i/(n+b_i)^{p_i} + c_i`, trọng số nhạy vòng kín `w_i`, mục
tiêu `Σ w_i e_i(n_i)` — toàn bộ số học hữu tỉ chính xác (`Fraction`),
float chỉ để in và lấy căn cho tỉ lệ RMSE. Bộ phân bổ so sánh: tối ưu
DP chính xác (oracle), tìm kiếm chung không trọng số (cực tiểu `Σ e_i`,
bỏ qua độ nhạy — baseline của abstract), tỉ lệ theo độ nhạy `n_i ∝ w_i`
(làm tròn largest-remainder), chia đều (thiết kế tay), greedy biên từng
tham số, và greedy mật độ trên menu kiến trúc rời rạc.

## Phát hiện chính

1. **Luật căn bậc hai, không phải tỉ lệ thuận.** Nghiệm liên tục KKT:
   `n_i + b_i ∝ √(w_i a_i)`, MSE tối thiểu `(Σ√(w_i a_i))²/(B+Σb_i)`.
   Phân bổ tỉ lệ thuận `w_i` (số mũ 1 thay vì 1/2) cấp quá tay cho mạng
   nhạy nhất: với `w=(1,2,9)`, `B=60`, tối ưu `(11,15,34)` MSE
   `391/840 ≈ 0,4655`; prop-w `(5,10,45)` MSE `0,5441`; chia đều
   `0,5714`; prop-`w²` `(1,3,56)` MSE `1,1579` — tệ hơn chia đều gấp
   đôi. Greedy biên từng tham số bằng đúng DP tối ưu trên mọi đường cong
   lồi trơn (census 48 trường hợp, 0 lệch) vì lợi ích biên giảm dần.

2. **Prop-w thua chia đều ở 34,6% census.** Quét `w ∈ {1,2,4,9}³`,
   `a ∈ {1,4}³`, `B ∈ {12,30,60}` (1.536 trường hợp): prop-w thắng chia
   đều 894 (58,2%), thua 532 (34,6%), thắng tìm-kiếm-chung-không-trọng-số
   chỉ 671 (43,7%). Xếp hạng độ nhạy đúng hướng nhưng sai số mũ thì
   không đủ; khi `a` lệch ngược `w`, tìm kiếm chung còn tệ hơn chia đều
   (`w=(9,1,1)`, `a=(1,1,16)`: joint `(9,10,41)` MSE `1,3719` so chia
   đều `1,2381`, tối ưu `(23,7,30)` MSE `63/62`).

3. **Mức giảm của abstract hàm ý độ nhạy lệch rất mạnh.** Tối ưu theo độ
   nhạy chỉ giảm RMSE trung vị 3,9% so với tìm kiếm chung trong census
   trên (tối đa 14,2%, >10% ở 114/1.536 trường hợp). Muốn đạt dải
   13,6–25,1% của abstract cần tỉ lệ nhạy cỡ 50–100 lần giữa hướng xe và
   hai đại lượng còn lại (`w=(1,1,100)`: giảm 31,4%; `w=(1,2,50)`,
   `a=(4,2,1)`: 28,7–32,5% so joint, 15,8–16,1% so chia đều). Mức giảm
   gần như **không đổi theo ngân sách** (31,1% ở `B=12` → 31,4% ở
   `B=120`) vì bài toán bất biến tỉ lệ khi `b ≪ B` — khớp định tính
   dải hẹp qua 5 ngân sách của abstract.

4. **Sàn sai số pha loãng mức giảm, không đổi phân bổ.** Thêm sàn
   `c = 1/100, 1/20, 1/5` cho mọi mạng: phân bổ tối ưu giữ nguyên
   `(11,15,34)` nhưng mức giảm RMSE so chia đều sụp 9,75% → 7,98% →
   4,63% → 1,80%. Phần sai số không giảm theo tham số (nhiễu cảm biến,
   mô hình hoá) đặt trần cho mọi thuật toán phân bổ.

5. **Độ trễ đặt trần kích thước mạng — ngân sách lớn hơn gây hại nếu ép
   tiêu hết.** Sai số hiệu dụng `a/(n+b) + d·n` (mạng lớn hơn, ước lượng
   cũ hơn): một mạng tối ưu tại `n* = 31` với `d=1/1000` (`n*=9, 19, 99`
   với `d=1/100, 1/400, 1/10000`, điều kiện biên chính xác
   `a/((n+b)(n+b+1)) ≤ d`). Với `w=(1,2,9)`, chi tiêu `≤B` bão hoà ở
   `(31,31,31)` — chỉ dùng 93 tham số dù `B=300`; ép tiêu hết thì phần
   thừa bị **đổ vào mạng ít nhạy nhất** `(224,43,33)` và MSE `0,9216`
   tệ hơn cả ngân sách ép-tiêu `B=60` (`0,7828`). Ràng buộc đúng là
   trần ngân sách, không phải đẳng thức.

6. **Sai số ước lượng độ nhạy: regret đối xứng theo log.** Ước lượng
   `w` của hướng xe lệch hệ số `f`: regret MSE `12,67%` (`f=1/4`) so
   `12,72%` (`f=4`); `3,50%` (`f=1/2`) so `2,87%` (`f=2`) — đánh giá
   thấp độ nhạy hại hơn đánh giá cao cùng hệ số. Lệch `f=9` cho MSE
   `0,6003`, tệ hơn chia đều `0,5714`: độ nhạy sai đủ lớn còn hại hơn
   không dùng độ nhạy.

7. **Menu kiến trúc rời rạc phá greedy.** Trên đường cong trơn greedy
   biên = tối ưu (mục 1), nhưng với menu rời rạc, greedy mật độ
   (lợi ích/tham số) thất bại kinh điển: ngân sách 10, nâng cấp 6 tham
   số lợi 6 (mật độ 1) chặn hai nâng cấp 5 tham số lợi 4,9 mỗi cái —
   greedy tốn 6, chi phí `24`; tối ưu DP chi phí `101/5 = 20,2`. Tìm
   kiếm kiến trúc thật là menu rời rạc, nên cần DP/knapsack chứ không
   phải xếp hạng mật độ.

8. **Bias triệt tiêu và lượng tử hoá đổi đáp án.** Bias có dấu
   `β_i = g_i/(n_i+1)` cộng kết hợp `(Σβ_i)²`: với `g=(6,-6,0)` chia
   đều triệt tiêu bias đúng 0 (tổng `4/7`) trong khi tối-ưu-phương-sai
   `(11,15,34)` để lại `β=1/8`; tối ưu biết bias dời 2 tham số thành
   `(13,14,33)`, tổng `29381/62475`. Ngân sách tính theo byte với
   bit/tham số `(8,4,2)` và 240 byte: tối ưu chi `(64,68,108)` byte =
   `(8,17,54)` tham số, MSE `191/495` — mạng hướng 2-bit phình to nhất
   dù ngân sách tham số thuần chỉ cho nó 34/60.

9. **Bỏ đói và sàn tối thiểu.** `w=(1,1,100)`, `B=10`: tối ưu nguyên bỏ
   đói hẳn hai mạng `(0,0,10)` MSE `122/11`, trong khi nghiệm liên tục
   cho `(1/12,1/12,59/6)`. Ép sàn mạng khả thi tối thiểu `n_min=5` ở
   `B=30` tốn MSE `107/21` so `118/27` không sàn (+16,6%); `n_min=8`
   tốn `62/9` (+57,6%). Số mũ học `p` cũng dời phân bổ mạnh: hướng xe
   học nhanh `p=2` thì tối ưu `B=90` tụt từ `(16,23,51)` xuống
   `(28,39,23)` — mạng nhạy nhất không còn nhận nhiều nhất.

## Chạy

```bash
python3 -m unittest discover -s tests   # 21 test, ~12 giây (census chiếm phần lớn)
python3 benchmarks/benchmark.py         # 11 bảng số liệu ở trên
```

Thư viện chuẩn thuần, Python ≥ 3.10.

## English summary

Exact rational simulation of sensitivity-driven parameter-budget
allocation (SP-NAS reconstruction, arXiv:2612.33580 abstract only):
three perception networks share an integer budget, error curves
`a_i/(n_i+b_i)^{p_i}+c_i`, closed-loop sensitivity weights `w_i`.
Findings: the KKT optimum allocates proportionally to `sqrt(w_i a_i)`,
not `w_i` — sensitivity-proportional allocation loses to an equal split
in 34.6% of a 1,536-case census; abstract-scale RMSE gains (13.6–25.1%
over joint search) require ~50–100x sensitivity skew and are nearly
budget-invariant; error floors dilute gains without changing the
allocation; latency caps useful network size (n*=31 at d=1/1000) so a
forced-spend budget dumps excess into the least sensitive network and a
larger budget hurts; sensitivity-estimation regret is log-symmetric;
density greedy fails on discrete architecture menus where marginal
greedy is exact on smooth convex curves; coherent signed biases cancel
under equal split; byte budgets with mixed precision reshape the
optimum. 21 unit tests, standard library only.
