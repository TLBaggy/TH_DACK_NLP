# 📚 Vietnamese Legal NLP — Phân Loại & Truy Xuất Văn Bản Pháp Luật

Dự án NLP cho **văn bản pháp luật Việt Nam**, gồm 2 module chính:

1. **Multi-task Classification** (`legal_multitask.ipynb`) — Phân loại đồng thời Lĩnh vực và Loại văn bản bằng PhoBERT.
2. **Legal RAG** (`legal_rag.ipynb`) — Hệ thống Retrieval-Augmented Generation để truy xuất điều khoản pháp luật liên quan theo câu hỏi tiếng Việt.

---

## 📁 Cấu Trúc Dự Án

```
.
├── legal_multitask.ipynb          # Notebook 1: Multi-task Classification
├── legal_rag.ipynb                # Notebook 2: Legal RAG
├── README.md
└── legal_nlp_data/                # Tự động tạo khi chạy
    ├── vanban_phapluat_clean.csv          ← Cache dataset
    ├── model_full_ft/                     ← Model fine-tuned
    │   ├── best_model.pt
    │   ├── model_weights.pt
    │   ├── tokenizer/
    │   └── config.json
    ├── faiss_index_full_ft.bin            ← FAISS index (fine-tuned)
    ├── faiss_index_baseline.bin           ← FAISS index (PhoBERT gốc)
    ├── corpus_full_ft.pkl
    ├── corpus_baseline.pkl
    ├── rag_results_full_ft.json
    └── ablation_results.json
```

---

## 🧩 Module 1 — Multi-task Classification

**File:** `legal_multitask.ipynb`

### Mô tả

Phân loại văn bản pháp luật theo **2 nhãn đồng thời** (multi-task learning):
- **Task 1 — Lĩnh vực:** Dân sự, Hình sự, Lao động, Thuế, Đất đai, Hành chính, Thương mại, Doanh nghiệp, Bảo hiểm, Giáo dục.
- **Task 2 — Loại văn bản:** Luật, Nghị định, Thông tư, Quyết định, Chỉ thị, Nghị quyết, Pháp lệnh.

### Kiến Trúc

```
Input Text → PhoBERT Encoder (shared)
                    ↓ [CLS] 768-dim
               ┌────┴────┐
            Head 1     Head 2
          (Lĩnh vực) (Loại VB)
```

### Dataset

| Thuộc tính | Giá trị |
|---|---|
| Nguồn | `th1nhng0/vietnamese-legal-documents` (HuggingFace) |
| Kho dữ liệu gốc | vbpl.vn |
| Số lượng | ~153,000 văn bản |
| Định dạng | `metadata.parquet` + `content.parquet` (~412 MB) |

Mỗi văn bản được **tách theo Điều** (ví dụ: "Điều 1.", "Điều 2.") → mỗi Điều trở thành 1 mẫu huấn luyện độc lập, tăng đáng kể số lượng dữ liệu.

### Phương Pháp Fine-tuning

Hỗ trợ 3 phương pháp — chọn qua biến `FINETUNE_METHOD`:

| Phương pháp | Mô tả | Batch Size (RTX 4050 6GB) |
|---|---|---|
| `full_ft` | Fine-tune toàn bộ tham số | 8 |
| `lora` | Low-Rank Adaptation | 16 |
| `qlora` | Quantized LoRA | 16 |

### Hyperparameters Mặc Định

```python
MODEL_NAME  = "vinai/phobert-base-v2"
MAX_LEN     = 256
EPOCHS      = 5
LR          = 2e-5       # Encoder
LR_HEAD     = 1e-4       # Classifier heads
ALPHA       = 0.5        # Trọng số loss Task 1
BETA        = 0.5        # Trọng số loss Task 2
```

### Metrics

- Accuracy
- Macro F1
- Weighted F1

---

## 🔍 Module 2 — Legal RAG

**File:** `legal_rag.ipynb`

### Mô tả

Hệ thống **Retrieval-Augmented Generation** cho phép hỏi đáp về pháp luật bằng tiếng Việt. Nhập câu hỏi tự nhiên, hệ thống trả về các Điều khoản liên quan nhất từ corpus.

### Luồng Hoạt Động

```
Câu hỏi tiếng Việt
        ↓
  PhoBERT Encoder (fine-tuned)
        ↓ Query Vector (768-dim)
   FAISS IndexFlatIP (L2 Normalized → Cosine Similarity)
        ↓ Top-K kết quả
  Trả về: Điều khoản + Lĩnh vực + Loại VB + Score
```

### Thành Phần

| Thành phần | Mô tả |
|---|---|
| **Encoder** | PhoBERT fine-tuned từ `legal_multitask.ipynb` |
| **Index** | FAISS `IndexFlatIP` — tìm kiếm vector cosine trên CPU/GPU |
| **Corpus** | Toàn bộ Điều khoản từ dataset (~153k mẫu) |
| **Output** | Top-K Điều liên quan + metadata (lĩnh vực, loại VB, score) |

### Cấu Hình

```python
FINETUNE_METHOD = "full_ft"   # Đổi sang "lora" hoặc "qlora" nếu cần
TOP_K           = 5           # Số kết quả trả về
BATCH_SIZE      = 64          # Batch size khi encode corpus
MAX_LEN         = 256
```

### Đánh Giá

So sánh **Precision@K** giữa:
- **PhoBERT gốc** (pretrained, chưa fine-tune)
- **PhoBERT fine-tuned** (sau khi train ở Module 1)

Kết quả lưu tại `legal_nlp_data/rag_results_{FINETUNE_METHOD}.json`.

---

## ⚙️ Yêu Cầu

### Phần Cứng

- GPU khuyến nghị: NVIDIA RTX 4050 6GB trở lên (hoặc tương đương)
- Dung lượng ổ cứng: ~5 GB (dataset + model + index)

### Phần Mềm & Thư Viện

```bash
pip install torch transformers datasets
pip install peft                  # LoRA / QLoRA
pip install faiss-cpu             # hoặc faiss-gpu nếu dùng GPU
pip install huggingface_hub pyarrow
pip install pandas numpy scikit-learn
pip install matplotlib seaborn tqdm
pip install beautifulsoup4 lxml
```

---

## 🚀 Hướng Dẫn Chạy

### Bước 1 — Multi-task Classification

1. Mở `legal_multitask.ipynb`
2. Chọn phương pháp fine-tuning tại **Section 2**:
   ```python
   FINETUNE_METHOD = "full_ft"   # hoặc "lora" / "qlora"
   ```
3. Chạy toàn bộ notebook. Lần đầu sẽ tải dataset ~420 MB từ HuggingFace (5–10 phút).
4. Model được lưu tại `legal_nlp_data/model_{FINETUNE_METHOD}/`.

### Bước 2 — Legal RAG

> ⚠️ **Yêu cầu:** Đã chạy xong Bước 1.

1. Mở `legal_rag.ipynb`
2. Đảm bảo `FINETUNE_METHOD` khớp với model đã train ở Bước 1.
3. Chạy toàn bộ notebook. Lần đầu build FAISS index mất **15–30 phút**.
4. Dùng hàm `legal_qa()` để hỏi tự do:
   ```python
   legal_qa("Cách xử lý tranh chấp đất", top_k=5)
   legal_qa("Khi chia tay thì có được chia tài sản không?", top_k=5)
   ```

---

## 💡 Lưu Ý

- **Cache tự động:** Dataset và FAISS index được cache lại sau lần chạy đầu tiên → các lần sau chạy rất nhanh.
- **Reproducibility:** Seed cố định ở `42` để đảm bảo kết quả tái hiện được.
- **TOKENIZERS_PARALLELISM:** Tắt tự động để tránh cảnh báo khi dùng DataLoader đa luồng.

---

## 🔭 Hướng Mở Rộng

- **Thêm LLM để sinh câu trả lời tự nhiên:**
  ```
  Câu hỏi → RAG (Top-K Điều) → LLM (VietAI/vietgpt, Qwen...) → Câu trả lời
  ```
- **Reranker:** Sau RAG lấy Top-20, dùng Cross-Encoder để rerank lấy Top-5 chính xác hơn.
- **Thử nghiệm ViLegalBERT** thay cho PhoBERT bằng cách đổi `MODEL_NAME`.
- **Tăng `TOP_K`** và đánh giá thêm Recall@K, MRR (Mean Reciprocal Rank).

---

## 📜 Nguồn Dữ Liệu

Dataset: [`th1nhng0/vietnamese-legal-documents`](https://huggingface.co/datasets/th1nhng0/vietnamese-legal-documents) — Văn bản pháp luật Việt Nam từ [vbpl.vn](https://vbpl.vn).
