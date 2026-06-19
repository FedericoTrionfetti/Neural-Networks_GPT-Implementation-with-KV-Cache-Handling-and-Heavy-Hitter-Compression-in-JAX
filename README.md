# GPT Implementation with KV Cache Handling & Heavy Hitter Compression

**Neural Networks for Data Science**  
**Master's Degree in Data Science**  
**Sapienza University of Rome**

This repository contains an advanced end-of-term project focusing on the architecture and inference optimization of Large Language Models. Built entirely from scratch using **JAX** and **Equinox**, the project features a custom GPT implementation and tackles the quadratic memory bottleneck of autoregressive generation using **KV Cache Compression**.

---

## 🧠 Project Overview

### 1. Custom GPT Implementation
The notebook includes a full implementation of a GPT-style Transformer model using JAX/Equinox. It covers:
- Token embedding and positional encoding.
- Multi-Head Attention mechanisms.
- Feed-Forward Networks (MLP blocks).
- Training loops utilizing `Optax` for optimization and `tiktoken` for tokenization.

### 2. The Memory Problem & KV Caching
In standard LLM generation, the Key-Value (KV) cache grows linearly with the sequence length. For long-form generation (e.g., long documents, extended conversations), the memory footprint of the KV cache becomes prohibitive. 

### 3. Solution: Heavy Hitter KV Cache Compression
To solve this memory bottleneck *without retraining the model*, I implemented a custom `HeavyHitterAttention` module inspired by the **H2O (Heavy Hitter Oracle)** algorithm (Zhang et al., 2024).

**How it works:**
- **Importance Scoring:** The module computes a global importance score for each past token by summing the attention weights across all attention heads.
- **Cache Partitioning:** 
  - *Window Tokens:* The most recent $N$ tokens are always retained, as recent context is critical for fluency.
  - *Historical Tokens:* Older tokens are ranked by their importance score.
- **Selective Eviction:** Tokens with low attention scores (often punctuation, stop words, or less relevant context) are evicted from the cache. Only the "Heavy Hitters" are kept.

Because this is an **inference-time optimization**, the underlying model weights and learned linguistic patterns remain completely unchanged, ensuring the model retains its predictive quality while drastically reducing its memory footprint.

## 📊 Analytics & Visualizations

The notebook includes detailed statistical analyses of the compression layer:
1. **Memory Footprint Comparison:** Tracking real-time cache size to demonstrate constant vs. linear memory growth.
2. **Compression Efficiency:** Measuring memory savings against generation quality (character overlap metric).
3. **Token Exclusion Analysis:** Systematic analysis to reveal exactly which tokens the algorithm chooses to evict under strict capacity budgets.

## 🛠️ Tech Stack
- **Frameworks:** JAX, Equinox, Optax
- **Tokenization:** OpenAI's `tiktoken`
- **Visualization:** Matplotlib, Numpy

## 👨‍💻 Author
**Federico Trionfetti**
Data Science Master's Degree (Honor Program) - Sapienza University of Rome
