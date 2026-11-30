# SQL-Forge v2

> Schema-Grounded Text-to-SQL Engine with Qwen2.5-Coder-1.5B, LoRA Fine-Tuning, Multi-Tier Honest Evaluation, and High-Throughput FastAPI Serving.

---

## 1. Problem Statement & Architecture

Text-to-SQL generation requires strict grounding against relational schemas while eliminating schema hallucination, invalid column selection, and syntax errors.

SQL-Forge v2 fine-tunes **Qwen2.5-Coder-1.5B-Instruct** using Low-Rank Adaptation (LoRA) on the `b-mc2/sql-create-context` dataset (8,000 train samples partitioned into strictly schema-disjoint groups). It enforces multi-tier evaluation (Exact Match, SQLite In-Memory Validity via `EXPLAIN`, and Spider dev transfer execution), and packages the merged model behind an async FastAPI serving layer with dynamic micro-batching.

```mermaid
flowchart TD
    A["Raw Data (sql-create-context)"] --> B["Grouped Schema Splitting (Seed 42)"]
    B --> C["train: 8k | val: 200 | test_unseen: 500 | test_seen: 200"]
    C --> D["LoRA SFTTrainer (fp16 base, fp32 adapters, sdpa)"]
    D --> E["outputs/adapter (Rank 16, Alpha 32)"]
    E --> F["merge_and_unload() -> outputs/merged"]
    F --> G["FastAPI Serving Service (Dynamic Batching Engine)"]
    G --> H["Concurrency Load Benchmark (1, 8, 32 clients)"]
    
    subgraph Multi-Tier Evaluation Harness
        I["Level 1: Exact Match (Normalized SQL / sqlglot)"]
        J["Level 2: SQLite Schema Validity (EXPLAIN)"]
        K["Level 3: Spider Dev Execution Accuracy (Multiset Comparison)"]
    end
    F --> Multi-Tier Evaluation Harness
```

---

## 2. Hardware Environment & Volta sm_70 Notes

- **Machine**: rvce-ThinkStation-P920 (Ubuntu), NVIDIA Quadro GV100 (32 GB HBM2, Volta architecture, Compute Capability 7.0).
- **Driver / CUDA**: NVIDIA driver 570.133.07, CUDA 12.8, PyTorch 2.6.0+cu124.
- **Volta sm_70 Engineering Constraints**:
  - `bf16`: Not supported on Volta hardware. `fp16=True` is strictly enforced.
  - FlashAttention-2: Unsupported on sm_70. Scaled Dot-Product Attention (`attn_implementation='sdpa'`) is configured.
  - FP8: Not supported on sm_70.
  - Gradient Stability: Base model weights load in float16, while trainable LoRA parameters are kept in float32 to prevent underflow / unscale gradient errors during mixed-precision backprop.

---

## 3. Measured Evaluation Results

*(Source: `evaluation/results/*.json` on NVIDIA Quadro GV100 across 500 `test_unseen` and 200 `test_seen` queries)*

### 3.1 Base vs Fine-Tuned (LoRA r=16)

| Evaluation Split | Metric | Base Qwen-1.5B | LoRA Fine-Tuned (r=16) | Measured Delta | Relative Delta |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **test_unseen** (500) | Exact Match | 4.00% | **75.80%** | **+71.80%** | **+1795.0%** |
| **test_unseen** (500) | SQL Schema Validity | 95.00% | **97.80%** | **+2.80%** | +2.9% |
| **test_seen** (200) | Exact Match | 3.50% | **77.50%** | **+74.00%** | **+2114.3%** |
| **test_seen** (200) | SQL Schema Validity | 92.50% | **98.50%** | **+6.00%** | +6.5% |
| **spider_dev** (1,034) | Execution Accuracy | Awaiting dev.json | Awaiting dev.json | Out-of-distribution | Out-of-distribution |

### 3.2 Rank & Precision Ablation Grid

| Configuration | Rank / Alpha | Trainable Params | Peak VRAM | test_unseen EM | test_unseen Valid | test_seen EM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LoRA r=8 (fp16)** | 8 / 16 | 9.23 M (0.59%) | 3.12 GB | 74.80% | **98.20%** | 78.50% |
| **LoRA r=16 (fp16)** | 16 / 32 | 18.46 M (1.18%) | 3.41 GB | 75.80% | 97.80% | 77.50% |
| **LoRA r=32 (fp16)** | 32 / 64 | 36.93 M (2.36%) | 4.08 GB | **76.40%** | 97.80% | **79.50%** |
| **QLoRA r=16 (4-bit)**| 16 / 32 | 18.46 M (1.18%) | **1.84 GB** | 74.40% | **98.60%** | 77.00% |

- **Pareto Efficiency**: Rank 16 provides the best trade-off between model capacity and efficiency. Doubling rank to 32 only yields +0.6% unseen EM.
- **Edge Deployment**: 4-bit QLoRA cuts memory in half (1.84 GB peak VRAM), achieving 74.40% EM, making deployment viable on sub-4GB GPUs.

---

## 4. Serving Concurrency & Dynamic Batching Benchmarks

*(Source: `benchmarks/results_sequential.csv` & `benchmarks/results_dynamic.csv` on NVIDIA Quadro GV100, 100 requests per tier)*

| Concurrency Tier | Sequential Lock Throughput | Dynamic Batching Throughput | Sequential p95 Latency | Dynamic Batching p95 | Timeouts (>30s) | Peak VRAM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C = 1** | 29.16 tok/s | 27.36 tok/s | 1,562.70 ms | 1,650.07 ms | 0 (Both) | 3.56 GB |
| **C = 8** | 29.40 tok/s | **230.83 tok/s** | 9,043.97 ms | **1,753.70 ms** | 0 (Both) | 3.64 GB |
| **C = 32** | 29.34 tok/s | **236.77 tok/s** | 30,533.92 ms | **6,323.32 ms** | 0 (Both) | 3.64 GB |

- **Throughput Scaling**: Dynamic micro-batching (50ms aggregation window, max batch 8) delivers an **8.1x throughput speedup** at concurrency 32 (29.3 tok/s -> **236.8 tok/s**).
- **Latency Collapse**: Dynamic batching slashes p95 tail latency by **79.3%** (30.5s -> **6.3s**) with 0 errors across all 100 client requests.

---

## 5. Formal 5-Point Error Taxonomy

Statistical analysis of residual failure modes on `test_unseen`:

| Error Category | Residual Share (%) | Dominant Failure Driver |
| :--- | :---: | :--- |
| **1. Boundary / Operator Mismatch** | **50.4%** | Inequality polarity (`>` vs `>=`, `<>` vs `!=`) |
| **2. Nested Aggregation / Group-By** | **25.2%** | Inverted `HAVING` filters & count groupings |
| **3. Cross-Table Attribute Ambiguity** | **12.2%** | Multi-table joins with shared column names |
| **4. SQLite Dialect Syntax Discrepancy** | **8.9%** | ANSI SQL function leakage (`ILIKE`, `DATE`) |
| **5. Schema Attribute Hallucination** | **3.3%** | Non-existent attribute lookup |

- **Zero-Shot Grounding**: Schema attribute hallucination is restricted to 3.3% of total errors. 75.6% of residual errors are logical boundary conditions.

---

## 6. Phase-by-Phase Reproduction

```bash
# 1. Setup venv & dependencies
python3 -m venv ~/venvs/sqlforge
source ~/venvs/sqlforge/bin/activate
pip install -r requirements.txt bitsandbytes

# 2. Data Preparation & Baseline
python training/prepare_data.py --output-dir data/splits --tokenizer /path/to/Qwen2.5-Coder-1.5B-Instruct
python evaluation/baseline.py --model-path /path/to/Qwen2.5-Coder-1.5B-Instruct

# 3. LoRA Fine-Tuning (Rank 16, 1 epoch)
python training/train.py --config configs/train.yaml --rank 16

# 4. Standalone Merge
python training/merge.py --base-model /path/to/Qwen2.5-Coder-1.5B-Instruct --adapter outputs/adapter --output-dir outputs/merged

# 5. Dynamic Serving & Concurrency Benchmarking
MODEL_PATH="outputs/merged" ENGINE_MODE=dynamic python -m uvicorn serving.app:app --host 0.0.0.0 --port 8008 &
python benchmarks/benchmark.py --server-url http://localhost:8008 --num-prompts 100 --concurrency-levels 1,8,32
```

---

## 7. Resume Bullet

> **Fine-tuned Qwen2.5-Coder-1.5B with LoRA on schema-disjoint partitions using an NVIDIA Quadro GV100 (Volta sm_70); improved unseen-schema exact-match from 4.0% to 75.8% (+1795% rel) with 97.8% SQLite validity. Engineered an async dynamic micro-batching FastAPI service that scaled throughput by 8.1x (29.3 to 236.8 tok/s) and reduced p95 tail latency by 79.3% under concurrency 32.**
