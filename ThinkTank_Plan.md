# ThinkTank: Teaching a Small Model to Think with Only Right-or-Wrong Feedback

> Reinforcement learning with verifiable rewards (RLVR) using GRPO on a small open language model, built, measured, and shipped end to end with a public demo website.

---

## 1. Problem Statement

Language models usually learn by imitating text written by humans. On math and logic questions this fails: they jump to an answer without really working it out.

DeepSeek-R1 showed a different route. Give the model a **reward only when its final answer is verifiably correct**, and over training it starts to reason step by step, check its own work, and try alternative approaches. Nobody wrote those reasoning traces for it.

**Core question:** *Can a small model (0.5B-1.5B parameters) learn to reason using only automatically checkable right/wrong feedback, and what exactly changes inside its behavior when it does?*

### Research questions (these make it a research project, not a tutorial)

1. Does reasoning behavior (longer thinking, self-checking, backtracking) emerge in small models, and at what training step?
2. How much do GRPO design choices matter: group size, KL penalty, std normalization, format reward?
3. Does RL give the model *new* ability, or only make it more reliable at things it could already sometimes do? (Measured with pass@1 versus pass@k.)
4. How does the model try to **cheat the reward** (reward hacking), and how do we detect and fix it?
5. Is a pure-RL start better or worse than a short SFT "cold start" first?

---

## 2. What We Are Building (Deliverables)

| # | Deliverable | Description |
|---|---|---|
| 1 | **Verifier library** | Programs that automatically check answers (math answer-matching, Countdown equation checker, optionally code execution) |
| 2 | **Minimal GRPO from scratch** | ~300-500 lines of PyTorch you write yourself, validated on a toy task |
| 3 | **Scaled GRPO training pipeline** | Training on real math data using TRL + vLLM, with logging and checkpoints |
| 4 | **Evaluation harness** | Reproducible scripts for GSM8K, MATH-500, pass@k, response length, self-check frequency |
| 5 | **Ablation study** | Controlled experiments that answer the research questions above |
| 6 | **Trained models** | Published on Hugging Face (LoRA adapters plus merged model, with model card) |
| 7 | **Reasoning-traces dataset** | Sampled outputs from every checkpoint, released as a dataset |
| 8 | **Website** | Live demo plus an interactive "training time machine" (details in section 8) |
| 9 | **Technical report** | README-level writeup plus a longer blog post or arXiv-style PDF |

---

## 3. Tech Stack

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.11 | Standard for ML |
| Core framework | **PyTorch** | You already know it; needed for the from-scratch GRPO |
| Base models | **Qwen2.5-0.5B-Instruct** (debugging), **Qwen2.5-1.5B** / **Qwen2.5-Math-1.5B** (main runs). Optional: Qwen3-1.7B-Base | Strong small models, permissive licenses, widely used in RLVR research so results are comparable |
| RL training | **Hugging Face TRL** (`GRPOTrainer`) for scaled runs; own implementation for the from-scratch version | Fast to run real experiments while still proving you understand the algorithm |
| Fast generation | **vLLM** | Generation dominates RL training time; vLLM makes sampling many answers far faster |
| Memory efficiency | **PEFT / LoRA**, **Unsloth** (optional), bf16, gradient checkpointing | Lets 1.5B models train on a single 24-80 GB GPU |
| Answer verification | **`math-verify`** (Hugging Face) plus custom regex/AST checkers | Robust math answer comparison (fractions, LaTeX, equivalent forms) |
| Code sandbox (stretch) | Docker or `subprocess` with timeouts and resource limits | Safe execution of model-written code |
| Datasets | `datasets` library: GSM8K, MATH, Countdown (generated), optionally MBPP/HumanEval | Standard, verifiable-answer data |
| Experiment tracking | **Weights & Biases** (public report) | Recruiters can see the real training curves |
| Evaluation | Custom scripts on vLLM; optionally `lm-evaluation-harness` for cross-checking | Speed and control |
| Config / reproducibility | YAML configs (Hydra or plain), fixed seeds, `uv` or `pip-tools` lockfile | Reproducible runs |
| Code quality | `pytest`, `ruff`, `pre-commit`, GitHub Actions | Real-developer signals |
| Frontend | **Next.js + TypeScript + Tailwind**, **Recharts** (or visx/D3) | You already know this stack |
| Demo backend | **FastAPI** + vLLM (OpenAI-compatible server) on **Modal** / **RunPod** / **Hugging Face Space** | Streaming inference for the playground |
| Cheap fallback demo | Quantized GGUF via **llama.cpp** on CPU, or precomputed examples | Keeps the demo alive without paying for a GPU all month |
| Hosting | **Vercel** (frontend), **Hugging Face Hub** (models + datasets) | Free tiers |

### Compute options (pick what you can access)

- **Free:** Kaggle notebooks (weekly free GPU quota) and Colab are fine for the 0.5B model, the toy task, and debugging.
- **Cheap rental:** RunPod, Vast.ai, Lambda, or Modal for the real 1.5B runs. A single A100/H100 for the main runs is enough.
- **Credits:** Check the GitHub Student Developer Pack and cloud student credits.
- Do all debugging on the 0.5B model and the toy task first, and only spend paid GPU hours on runs you are confident in.

---

## 4. The Algorithm (what you must understand and implement)

### GRPO (Group Relative Policy Optimization), in plain words

For each question:

1. Sample a **group of G answers** from the current model (for example G = 8 or 16).
2. Score every answer with the verifier (reward).
3. Compare each answer to its own group: answers better than the group average get pushed up, worse ones get pushed down. There is no separate value/critic model, which is what makes GRPO cheaper than PPO.
4. Keep the model close to a reference model with a small KL penalty so it doesn't drift into nonsense.

```
Advantage:   A_i = (r_i - mean(r_1..r_G)) / (std(r_1..r_G) + eps)

Ratio:       rho_{i,t} = pi_theta(o_{i,t} | q, o_{i,<t}) / pi_old(o_{i,t} | q, o_{i,<t})

Loss:        L = - (1/G) * sum_i (1/|o_i|) * sum_t  min( rho_{i,t} * A_i ,
                                                       clip(rho_{i,t}, 1-eps, 1+eps) * A_i )
                 + beta * KL(pi_theta || pi_ref)
```

### Variants to implement as ablations

- **Dr. GRPO:** remove std normalization and length normalization to reduce length bias.
- **DAPO-style tricks:** clip-higher, dynamic sampling (drop prompts where all answers are right or all wrong), token-level loss.
- **No-KL:** set beta = 0 and compare stability.

### Reward design

| Reward | How it works |
|---|---|
| **Correctness** (main) | 1.0 if the final answer verifies against ground truth, else 0 |
| **Format** | Small bonus if the output follows `<think> ... </think><answer> ... </answer>` |
| **Length / overlong penalty** (optional) | Penalize runaway or truncated outputs |
| **Language consistency** (optional) | Penalize switching languages mid-reasoning |

Rule: **keep rewards simple and verifiable**. Every extra reward term is a new way for the model to cheat.

### Prompt template (fixed across experiments)

```
System: You are a helpful assistant. Think through the problem step by step
inside <think> </think> tags, then give only the final answer inside <answer> </answer> tags.
User: {problem}
```

---

## 5. Datasets and Evaluation

### Training data

| Dataset | Use |
|---|---|
| **Countdown** (generated by you) | Toy task for validating your from-scratch GRPO; given numbers and a target, build an equation |
| **GSM8K train** | Grade-school math, easiest real task |
| **MATH train** (12.5k) | Harder competition-style math |
| Optional: curated mixes (difficulty-filtered) | Curriculum experiments |
| Stretch: **MBPP / HumanEval-style** code tasks | Code reasoning with test-case rewards |

### Evaluation (never evaluate on training data)

| Metric | Where |
|---|---|
| Accuracy (pass@1) | GSM8K test, MATH-500 |
| **pass@k** (k = 1, 4, 16, 64) | Same sets; answers the "new ability vs reliability" question |
| Average response length over training | Tracks emergence of longer thinking |
| Self-verification rate | Frequency of phrases like "wait", "let me check", "recheck", "alternatively" |
| Format-compliance rate | Fraction of outputs following the tag format |
| Reward-hacking audit | Manually inspect high-reward outputs from each checkpoint |

Always record the **untouched base model's baseline** with the same prompt and evaluation code, so every improvement is measured honestly.

---

## 6. Repository Structure

```
thinktank/
├── README.md
├── LICENSE
├── pyproject.toml
├── configs/
│   ├── countdown_scratch.yaml
│   ├── gsm8k_grpo_0.5b.yaml
│   ├── math_grpo_1.5b.yaml
│   └── ablations/
├── thinktank/
│   ├── rewards/
│   │   ├── math_verifier.py
│   │   ├── countdown_verifier.py
│   │   ├── format_reward.py
│   │   └── code_sandbox.py          # stretch
│   ├── grpo_scratch/
│   │   ├── sampler.py               # group sampling with KV cache
│   │   ├── advantage.py
│   │   ├── loss.py                  # clipped objective + KL
│   │   └── trainer.py
│   ├── training/
│   │   └── run_trl_grpo.py          # scaled runs with TRL + vLLM
│   ├── eval/
│   │   ├── run_eval.py
│   │   ├── pass_at_k.py
│   │   └── behavior_metrics.py      # length, self-check rate, format rate
│   ├── data/
│   │   ├── build_countdown.py
│   │   └── prepare_math.py
│   └── analysis/
│       ├── plots.py
│       └── hacking_audit.py
├── tests/                            # unit tests for verifiers, advantage, loss
├── scripts/                          # launch, export checkpoints, push to HF
├── results/                          # JSON/CSV of every run and eval
├── web/                              # Next.js site (section 8)
└── docs/
    ├── report.md
    └── figures/
```

---

## 7. Build Phases (do in order; each ends with a checkpoint you can verify)

### Phase 0: Setup and baselines
- [ ] Create repo, environment, lockfile, W&B project, and CI skeleton.
- [ ] Load the 0.5B and 1.5B models; confirm generation works in vLLM.
- [ ] Write the eval harness and record **base-model baselines** on GSM8K and MATH-500 with the fixed prompt.
- **Done when:** a results table of baselines exists and is reproducible from one command.

### Phase 1: Verifiers and rewards
- [ ] Math answer extraction and checking using `math-verify` with fallbacks.
- [ ] Countdown generator and equation checker.
- [ ] Format reward.
- [ ] Unit tests with tricky cases (fractions, units, negative numbers, wrong tags, empty output, multiple answers).
- **Done when:** the verifier agrees with hand-labeled samples on a 100+ example test set.

### Phase 2: GRPO from scratch (the part that proves you understand it)
- [ ] Group sampling, reward computation, advantage normalization.
- [ ] Clipped policy loss, KL penalty against a frozen reference model, masking of prompt tokens.
- [ ] Training loop with logging, checkpointing, and resume.
- [ ] Validate on **Countdown** with the 0.5B model: reward should rise steadily.
- [ ] Sanity checks: advantages sum to about zero per group; loss is finite; KL stays bounded; overfit a tiny set on purpose to confirm learning works.
- **Done when:** your own implementation measurably improves Countdown accuracy over the base model.

### Phase 3: Scale up with TRL + vLLM
- [ ] Reproduce the setup with `GRPOTrainer` and vLLM generation.
- [ ] Run on GSM8K with 0.5B, then MATH with 1.5B.
- [ ] Add checkpoints at a regular step interval for later analysis.
- [ ] Cross-check: TRL results should be in the same ballpark as your scratch implementation on the same task.
- **Done when:** a full run shows improved GSM8K / MATH-500 accuracy over baseline with clean W&B curves.

### Phase 4: Ablations and analysis (the research part)
Run controlled comparisons, changing one thing at a time, ideally with 2-3 seeds on the small model:

- [ ] Group size: 4 vs 8 vs 16.
- [ ] KL coefficient: 0 vs small vs larger.
- [ ] With vs without format reward.
- [ ] Std normalization (GRPO) vs none (Dr. GRPO).
- [ ] Base model vs instruct model as the starting point.
- [ ] Pure RL vs short SFT cold start.
- [ ] Model size: 0.5B vs 1.5B.
- [ ] pass@k comparison before and after RL.
- [ ] Reward-hacking audit: read the highest-reward outputs and document every exploit you find and each fix.
- [ ] "Aha moment" analysis: when does self-correction language first rise, and does it correlate with accuracy?
- **Done when:** each research question in section 1 has a figure and an honest answer, including "no clear effect" where that's the truth.

### Phase 5: Stretch goals (only if time allows)
- [ ] **Code reasoning:** sandboxed execution reward on MBPP-style tasks.
- [ ] **Curriculum:** order training by difficulty and compare.
- [ ] **Process-level analysis:** probe whether answers get shorter or longer by problem difficulty.
- [ ] **Multilingual twist:** train or evaluate on Gujarati/Hindi math word problems and see whether reasoning transfers.
- [ ] **Distillation:** use your best model's traces to train a smaller one with SFT and compare with RL directly.

### Phase 6: Website
See section 8.

### Phase 7: Release
- [ ] Push models, adapters, and trace dataset to Hugging Face with model cards that state limitations.
- [ ] Publish the public W&B report.
- [ ] Final README with results table, key figures, and exact reproduction commands.
- [ ] Technical report/blog post.
- [ ] 2-3 minute demo video.

---

## 8. The Website

**Purpose:** make the research understandable and impressive in 60 seconds to a recruiter, and explorable for a researcher.

### Pages

| Page | What it has |
|---|---|
| **Home** | Hero line, one-paragraph problem statement, headline result numbers, links to GitHub / Hugging Face / report |
| **Playground** | Type a math problem; see **base model vs ThinkTank side by side**, streaming, with the `<think>` section collapsible |
| **Training Time Machine** (signature feature) | A slider across training checkpoints (step 0 → final). The same fixed problem is answered by each checkpoint, so visitors literally watch reasoning emerge. Powered by **precomputed outputs stored as JSON**, so it costs nothing to host |
| **Training Lab** | Interactive charts: reward, accuracy, response length, KL, entropy, self-check rate; toggle between ablation runs |
| **Aha Gallery** | Curated real examples where the model catches and fixes its own mistake, plus a "reward hacking hall of shame" |
| **How GRPO Works** | Visual step-by-step explainer: sample group, score, compare, update (animated). This is where your teaching skill shows |
| **Results and Ablations** | Tables and figures for each research question |
| **Reproduce** | Commands, hardware needed, cost estimate |

### Frontend
Next.js (App Router), TypeScript, Tailwind, Recharts, Framer Motion for the explainer animation. Deploy on Vercel.

### Backend (only for the live playground)
FastAPI proxy, with vLLM's OpenAI-compatible server on Modal or RunPod, streaming via Server-Sent Events. Add rate limiting and a request size cap. If you don't want to pay for an always-on GPU, make the playground a **precomputed examples picker plus an optional "run live" button** that wakes the server on demand, and keep the Time Machine fully static.

---

## 9. Risks and Mitigations

| Risk | What it looks like | Mitigation |
|---|---|---|
| Training instability | Loss spikes, reward collapses, outputs turn to gibberish | Lower learning rate, add or raise KL, smaller batch, gradient clipping; debug on 0.5B first |
| Reward hacking | Model outputs only the tags, guesses, or exploits the verifier | Audit outputs every few hundred steps; tighten the verifier; keep rewards minimal |
| No reasoning emerges at small scale | Accuracy rises but length and self-checking don't | Valid finding; report it, then try the math-specialized base model or an SFT cold start |
| Out of memory | CUDA OOM during generation or backprop | LoRA, bf16, gradient checkpointing, shorter max length, smaller group size |
| Slow generation | GPU idle while sampling | vLLM, larger batches, cap max new tokens |
| Eval leakage | Test problems leak into training data | Strict train/test split; check base-model contamination notes |
| Overclaiming | Compares unfairly to published numbers | Always compare to your own baseline with identical prompts; state clearly what is and isn't comparable |
| Budget overrun | Many long runs | Plan ablations on the 0.5B model; only the headline run uses 1.5B |

---

## 10. Definition of Done

The project is strong enough to showcase when all of these are true:

- [ ] Your own GRPO implementation works and is tested.
- [ ] A scaled run beats the base model on GSM8K and MATH-500 using the same prompt and evaluation code.
- [ ] At least 4 ablations are completed with honest write-ups.
- [ ] pass@k analysis is included.
- [ ] A reward-hacking audit is documented.
- [ ] Models and traces are on Hugging Face with model cards.
- [ ] The website is live with at least the Time Machine, Training Lab, and How GRPO Works pages.
- [ ] The README has a results table, figures, and one-command reproduction.
- [ ] A blog post or report explains what worked, what failed, and why.

---

## 11. How to Present It

**Tagline:** *Teaching a small model to think, using only right-or-wrong feedback.*

**Resume bullets (fill in your real numbers):**
- Implemented GRPO reinforcement learning from scratch in PyTorch and scaled it with TRL and vLLM to train a 1.5B-parameter model on verifiable math rewards, improving MATH-500 accuracy from X% to Y%.
- Designed and ran N controlled ablations (group size, KL penalty, normalization, cold-start SFT) and analyzed reasoning emergence, pass@k, and reward hacking.
- Built an interactive website with a training "time machine" showing reasoning emerge across checkpoints; released models, traces, and a technical report publicly.

**Honesty rules for your write-up:**
- Report your own baseline and your own numbers, not borrowed ones.
- Include failed runs and what you learned from them.
- Don't claim to match DeepSeek-R1; say what you reproduced at small scale and what you didn't.

---

## 12. Key References (read these first)

- DeepSeek-R1 paper and DeepSeekMath paper (where GRPO is introduced)
- "Understanding R1-Zero-Like Training" (Dr. GRPO)
- DAPO paper (practical RL tricks at scale)
- TinyZero project (Countdown reproduction at small scale)
- Hugging Face TRL `GRPOTrainer` docs and the Open-R1 project
- Papers questioning whether RLVR expands reasoning capacity (the pass@k debate)

*Name and scope are flexible: the repo can be renamed on GitHub at any time without breaking old links.*
