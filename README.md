# 🚀 LLM Performance & Cost Benchmarking with MLflow

A **production-ready reference project** demonstrating how to **evaluate, compare, and select Large Language Models (LLMs)** using **MLflow metrics, parameters, and artifacts**.

This repository focuses on **real-world decision making** for LLMs — not just logging — by combining **latency, throughput, memory usage, and cost estimation** into a single, reproducible workflow.

---

## 🎯 What this project solves

In production, choosing an LLM is not only about output quality. You must answer:

* Which model is **fast enough**?
* Which model is **cheap enough**?
* Which model fits **GPU / CPU memory constraints**?
* Which configuration can be **safely promoted to production**?

This project shows how to answer those questions using **MLflow as the system of record**.

---

## 🧩 Key Features

* ⏱ **Accurate generation latency measurement** (GPU-safe)
* 🔢 **Tokens-per-second throughput tracking**
* 🧠 **CPU & GPU memory profiling** (peak usage)
* 💰 **Cost estimation per request / per 1K tokens**
* 📊 **Side-by-side run comparison in MLflow UI**
* 🚦 **Rule-based model selection & promotion**
* 🔁 Reproducible experiments via logged params & artifacts

---

## 🏗 Architecture Overview

```
Prompt → Tokenizer → LLM → Metrics Collector
                     ↓
                MLflow Tracking
                     ↓
           Model Comparison & Selection
```

MLflow acts as:

* Experiment tracker
* Performance benchmark store
* Cost accounting layer
* Promotion gate for production models

---

## 📦 Metrics Logged

| Metric                 | Description                   |
| ---------------------- | ----------------------------- |
| `latency_ms`           | End-to-end generation latency |
| `output_tokens`        | Number of tokens generated    |
| `tokens_per_second`    | Throughput metric             |
| `gpu_peak_memory_mb`   | Peak GPU memory used          |
| `cpu_memory_rss_mb`    | Process CPU memory usage      |
| `cost_usd_per_request` | Estimated inference cost      |

These metrics allow **objective model comparison**.

---

## ⚙️ Parameters Logged

| Parameter        | Example     |
| ---------------- | ----------- |
| `model_name`     | Qwen2.5-7B  |
| `quantization`   | fp16 / int8 |
| `temperature`    | 0.2         |
| `max_new_tokens` | 100         |
| `batch_size`     | 1           |
| `prompt_version` | v1.0        |

Parameters ensure **full reproducibility and auditability**.

---

## 🔧 LoRA Hyperparameters (What They Control & Why They Matter)

When fine-tuning LLMs with **LoRA**, model behavior is influenced by multiple hyperparameters. Each configuration should be treated as a **separate MLflow run** and evaluated holistically (quality, performance, and cost).

| Parameter         | Why it matters                                                                                           |
| ----------------- | -------------------------------------------------------------------------------------------------------- |
| `lora_r`          | Controls adapter capacity. Higher values increase expressiveness but raise overfitting and memory usage. |
| `lora_alpha`      | Scaling factor for LoRA updates. Impacts how strongly the adapter modifies base weights.                 |
| `lora_dropout`    | Regularization for LoRA layers. Improves training stability and reduces overfitting.                     |
| `target_modules`  | Defines which model layers are adapted (e.g. `q_proj`, `v_proj`). Critical for task alignment.           |
| `learning_rate`   | Controls convergence speed. Too high causes instability, too low slows adaptation.                       |
| `epochs`          | Determines under- vs over-fitting. Must be tuned relative to dataset size and diversity.                 |
| `dataset_version` | Tracks data evolution and drift. Ensures LoRA improvements are attributable to data, not randomness.     |

These parameters **do not determine the final model alone** — they must be evaluated alongside latency, memory usage, and cost metrics to select a production-ready configuration.

---

## 🧪 Example Benchmark Code

```python
with mlflow.start_run():
    mlflow.log_params({
        "model_name": "Qwen2.5-7B",
        "temperature": 0.2,
        "max_new_tokens": 100
    })

    mlflow.log_metrics({
        "latency_ms": latency * 1000,
        "tokens_per_second": tokens_per_sec,
        "gpu_peak_memory_mb": gpu_peak_mb,
        "cpu_memory_rss_mb": cpu_mem_mb,
        "cost_usd_per_request": cost_usd
    })
```

---

## 🔍 Model Comparison Workflow

1. Run benchmarks for multiple models / configs
2. Open **MLflow UI → Experiments**
3. Select multiple runs
4. Click **Compare**
5. Evaluate trade-offs:

   * Latency vs cost
   * Memory vs throughput
   * Quality vs efficiency

---

## 🚦 Production Model Selection (Rule-Based)

Example promotion rule:

```text
Promote model if:
- latency_ms < 1200
- gpu_peak_memory_mb < 14000
- cost_usd_per_request < 0.01
```

This enables:

* Automated CI/CD gating
* Safe rollouts
* Cost-aware scaling

---

## 📈 Cost Estimation Strategy

Supported cost models:

* **GPU time-based** (self-hosted LLMs)
* **Token-based** (API or internal accounting)
* **Batch-aware cost sharing** (vLLM / serving)

Cost is computed by the user and logged as MLflow metrics for transparency.