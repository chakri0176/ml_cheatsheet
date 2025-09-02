# ML Handbook & Cheatsheet (PMLE Edition)

> Use this as your *fast recall* before the exam and while building on GCP.

## 0) What the exam rewards
- Framing problems, picking the *right* GCP service, end‑to‑end *MLOps literacy*, and **Responsible AI**.
- Prefer managed/low‑ops (BigQuery ML, Vertex AI) unless constraints demand custom.
- Always tie choices to **cost, latency, throughput, reliability, and governance**.

## 1) Probability & Stats
- **Bayes:** P(A|B) = P(B|A)P(A)/P(B).  
- **Expect/Var:** E[X], Var(X)=E[X²]-E[X]². For independent X,Y: Var(X+Y)=Var(X)+Var(Y).
- **Bias–variance:** Err ≈ Bias² + Variance + Noise. Regularize/average to reduce variance; add features/complexity to reduce bias.
- **Confidence interval (mean, large n):** \bar{x} ± z_{α/2}·σ/√n.  
- **Hypothesis testing:** define H0, choose α, compute test stat → p‑value; watch multiple testing & leakage.
- **Common dists:** Bernoulli, Binomial (n,p), Normal(μ,σ²), Exponential(λ), Poisson(λ).

## 2) Linear Algebra & Calc
- **Dot/Norm:** x·y = Σ xᵢyᵢ, ||x||₂ = √(Σ xᵢ²). Cosine sim = (x·y)/(||x||||y||).
- **Matrix ops:** (AB)ᵀ = BᵀAᵀ; (A⁻¹)⁻¹=A.  
- **SVD:** A = UΣVᵀ (PCA uses top‑k V).  
- **Gradients:** Chain rule; ∇(1/2||Ax-b||²)=Aᵀ(Ax-b).

## 3) Optimization
- **GD:** θ←θ−η∇L. **SGD:** noisy gradient; faster per step.  
- **Momentum/Adam:** accumulate velocity/1st‑2nd moments.  
- **Schedules:** step, cosine, warmup.  
- **Regularization:** L2 (weight decay), L1 (sparsity), dropout, early‑stopping.  

## 4) Core Algorithms
- **Linear/Logistic:** closed‑form vs iterative; decision boundary; odds= p/(1-p).  
- **Trees/Ensembles:** RF (variance↓), GBM/XGBoost (bias↓).  
- **SVM:** large‑margin; kernels (RBF).  
- **Clustering:** k‑means (euclidean), GMM (soft); choose k via elbow/silhouette.  
- **Dim‑red:** PCA (linear), t‑SNE/UMAP (non‑linear; viz).  
- **Time‑series:** stationarity, ARIMA, Prophet; walk‑forward CV.

## 5) Deep Learning Essentials
- **Activations:** ReLU, GELU, sigmoid/tanh (saturation).  
- **Init:** He (ReLU), Xavier (tanh).  
- **CNN:** conv→BN→pool; receptive field; padding/stride.  
- **RNN/LSTM/GRU:** sequence modeling; vanishing gradients → gated units.  
- **Transformers:** self‑attention Q,K,V; O(n²) attention; masking; positional encodings.  
- **Losses:** CE for classification, MSE/MAE for regression, focal for class‑imbalance.  

## 6) NLP & LLMs
- **Tokenization:** WP/BPE. **Embeddings:** static vs contextual.  
- **Fine‑tuning:** full, LoRA/PEFT; prompt/adapter tuning for efficiency.  
- **RAG:** retrieval → grounding → generation; evaluate faithfulness, answer quality, context recall.  
- **Metrics:** BLEU/ROUGE (text), perplexity (LM), human eval for GenAI.

## 7) Computer Vision
- **Augmentations:** flip/rotate/crop/color‑jitter/cutout/mixup.  
- **Architectures:** ResNet (skip), EfficientNet (compound scaling), ViT (patches+transformer).  

## 8) Data & Features
- **Leakage:** avoid using post‑event info.  
- **Skew:** train/serving drift; monitor.
- **Feature Store:** online (low‑latency) vs offline (batch); same transformations for train & serve.

## 9) Metrics Cheatsheet
- **Classification:** Accuracy, Precision=TP/(TP+FP), Recall=TP/(TP+FN), F1=2PR/(P+R). ROC‑AUC vs PR‑AUC (prefer PR‑AUC for imbalance).  
- **Regression:** RMSE, MAE, R².  
- **Ranking:** NDCG@k, MAP.  
- **Calibration:** reliability diagram; Brier score.

## 10) MLOps on Google Cloud (map the concept → product)
- **Ingest/Process:** Pub/Sub, Dataflow (Beam), Dataproc (Spark).  
- **Store/Query:** Cloud Storage, BigQuery (partitions, clustering).  
- **Develop/Track:** Vertex AI Workbench, Experiments, TensorBoard.  
- **Build/Train/Tune:** Vertex AI Custom/AutoML, Hyperparameter Tuning (Vizier), GPUs/TPUs.  
- **Low‑code:** BigQuery ML for SQL‑first modeling.  
- **Serve:** Vertex AI Prediction (online/batch), private/public endpoints, A/B & traffic‑split.  
- **Features:** Vertex AI Feature Store (online/offline).  
- **Pipelines/Orchestrate:** Vertex AI Pipelines (KFP/TFX), Cloud Composer for cross‑service orchestration.  
- **Registry/Lineage:** Vertex Model Registry, ML Metadata.  
- **Monitor:** Vertex Model Monitoring, Explainable AI.  
- **GenAI:** Model Garden (deploy/tune/eval OSS & Google models), Agent Builder for RAG/agents.

## 11) Responsible AI (always mention)
- **Fairness:** subgroup metrics; disparate impact; counterfactual tests.  
- **Privacy:** least data, PII handling, DLP, regionalization.  
- **Safety:** guardrails, eval for toxicity/hallucinations, human‑in‑the‑loop.  
- **Governance:** approvals, audit trails, model cards, data lineage.

## 12) Patterns to Remember (from ML Design Patterns)
- **Reframing:** classification↔ranking; forecasting↔seq2seq.  
- **Transform:** feature crosses, bucketing, embeddings.  
- **Improve:** ensembling, distillation, cascading.  
- **Efficiency:** caching, warm starts, early stopping.  
- **Ops:** pipeline orchestration, continuous training, canary deploy.

## 13) Troubleshooting Playbook
1) Reproduce & isolate → 2) Check data (schema, skew, nulls) → 3) Overfit a tiny subset → 4) Sanity metrics → 5) Simplify model → 6) Add monitoring & alerts → 7) Rollback plan.

## 14) Exam Day Tips
- Read the **stem first**, then scan options for wrong‑first elimination.  
- Map each scenario to **cost/latency/ops** + **managed vs custom** choice.  
- If two answers seem right, pick the **most managed** that meets requirements.

---

### One‑page Formula Recap
- Bayes, CE/MSE, precision/recall/F1, ROC vs PR, regularization, GD/Adam updates, PCA eigenvectors, softmax, attention (softmax(QKᵀ/√d)·V).