# Kế hoạch cài đặt độc lập

Nguồn thiết kế: `paper/TANGO.pdf` (arXiv:2408.10084v2, ICML 2025),
`clustering-paper.md` và yêu cầu đính kèm của người dùng. Không đọc source TANGO
chính thức hoặc bên thứ ba trong giai đoạn A. Không commit/push. Giữ thay đổi
`requirements.txt` đã tồn tại trước nhiệm vụ.

1. Phase 0: đọc PDF/text và hình Figure 2, kiểm tra môi trường, phân tích công thức.
2. Phase 1: sparse weighted SNN, density top-k, strict-density leader và rank;
   kiểm thử bằng giá trị tính tay và oracle nhỏ.
3. Phase 2: typicality theo thứ tự density, cắt cạnh một lần, roots/sub-clusters;
   đối chiếu phương trình và linear solve nhỏ.
4. Phase 3: co graph theo sub-cluster, DSU và Kruskal; đối chiếu Floyd max-min.
5. Phase 4: orchestration TANGO, spectral precomputed, Hungarian ACC và integration.
6. Phase 5: pytest, 4 synthetic datasets, WDBC k=86, kiểm tra lặp lại.
7. Phase 6: notebook Jupyter có output thật, tài liệu tiếng Việt, độ phức tạp.
8. Phase 7: lưu SHA256 trạng thái độc lập; ghi rõ chưa đối chiếu source chính thức
   nếu không thực hiện môi trường tham chiếu riêng.
9. Phase 8: review cuối, chạy lại tests, đối chiếu các artifact.

Quyết định sơ bộ: tie KNN theo (distance,index), similarity ties theo index;
raise khi d_max=0 hoặc toàn bộ raw density=0; model yêu cầu k>=2; tách leaders
và parents; giữ A không chuẩn hóa và C liên cụm >=1; mặc định contracted graph
theo Appendix A.2. Không đồng nhất cách này với literal Definition 5 khi C>1.
Notebook dùng Jupyter `.ipynb` và Google Colab theo quyết định đã được giảng viên
xác nhận trong `AGENTS.md`, ưu tiên hơn yêu cầu nền tảng gốc trong
`clustering-paper.md`. Giữ nguyên W&B, logic và cấu hình khoa học; xem
[hồ sơ chuyển đổi](notebook_platform_migration.md) cho inventory và kiểm tra.
