<div align="center">

<!-- Logo: replace this comment with
<img src="https://raw.githubusercontent.com/skyoo2003/krite/main/docs/assets/logo.svg" alt="Krite logo" width="280">
-->

<h1>Krite</h1>

<p><b>An open decision model with a Rust runtime.</b><br>
Send a state and typed questions. Get calibrated probabilities, not generated text.</p>

<p>
  <a href="https://github.com/skyoo2003/krite/actions/workflows/ci.yml"><img src="https://github.com/skyoo2003/krite/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status"></a>
  <a href="https://crates.io/crates/krite-cli"><img src="https://img.shields.io/crates/v/krite-cli?logo=rust&label=krite-cli" alt="krite-cli version on crates.io"></a>
  <a href="https://pypi.org/project/krite/"><img src="https://img.shields.io/pypi/v/krite?logo=python&logoColor=white&label=krite" alt="krite version on PyPI"></a>
  <a href="https://github.com/skyoo2003/krite/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="Apache-2.0 license"></a>
</p>

<p>
  <a href="#quick-start">Quick start</a> ·
  <a href="#question-types">Question types</a> ·
  <a href="#results">Results</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#packages">Packages</a> ·
  <a href="#documentation">Documentation</a>
</p>

</div>

- **State reuse.** Krite encodes a state once, independently of any question, and reuses it across requests.
- **Order invariance.** One shared scorer rates every candidate, so option order cannot change a decision.
- **Calibrated output.** Temperatures fitted for each question type and candidate count turn scores into probabilities.
- **Jev-compatible API.** The server speaks [Protocol v1](https://github.com/skyoo2003/krite/blob/main/docs/protocol/v1.md) (`POST /v1/systemone`), and the official Jev SDK [works against it](https://github.com/skyoo2003/krite/blob/main/docs/runtime.md#jev-compatibility).
- **Local inference.** The runtime uses [Candle](https://github.com/huggingface/candle) on Apple Metal or the CPU.

## Demo

<!-- Demo: replace the line below with
<img src="https://raw.githubusercontent.com/skyoo2003/krite/main/docs/assets/demo.gif" alt="Krite answering typed questions about a state" width="800">
-->

_The demo will be added after the final model is trained._

## Quick start

> **The model is still in training.** `Krite-1.0-0.15B` is not on Hugging Face yet, so the download in step 1 works only after the release.

### Run the server

You need a Rust toolchain and the `hf` command (`pip install huggingface_hub`).

1. Install the `krite` binary and download the model.

   ```bash
   cargo install krite-cli
   hf download skyoo2003/Krite-1.0-0.15B --local-dir Krite-1.0-0.15B
   ```

2. Start the server. It listens on `127.0.0.1:8110` and has no authentication.

   ```bash
   krite serve --model Krite-1.0-0.15B
   ```

3. In another terminal, send a request.

   ```bash
   curl -s http://127.0.0.1:8110/v1/systemone -H 'content-type: application/json' -d '{
     "state": "I was charged twice for my subscription this month. Please refund one of the payments.",
     "questions": {
       "route": {
         "type": "choice",
         "instructions": "Which team should handle this?",
         "criteria": {
           "billing": "payments, refunds, invoices",
           "shipping": "delivery and tracking",
           "technical": "bugs, login, app errors"
         }
       }
     }
   }'
   ```

The response has one answer per question. The numbers here only illustrate the format:

```json
{
  "model": "Krite-1.0-0.15B",
  "answers": {
    "route": {
      "type": "choice",
      "choice": "billing",
      "probabilities": {"billing": 0.9, "shipping": 0.04, "technical": 0.06},
      "confidence": 0.643
    }
  },
  "usage": {"input_tokens": 66, "output_tokens": 0},
  "latency_ms": 8.1
}
```

### Use it from Python

The `krite` package runs the same runtime in process, without a server. Wheels cover macOS arm64 and Linux x86_64 on CPython 3.11 or later.

```bash
pip install krite
```

The model directory is the one from step 1.

```python
import krite

k = krite.Krite("Krite-1.0-0.15B")
print(k.decide({"state": "I was charged twice.", "questions": {"refund": {"type": "noul"}}})["answers"])
```

## Question types

You define the questions and their candidates in each request.

| Type | Use it to | `criteria` | Main output |
|---|---|---|---|
| `choice` | Pick one named option | Object of option names and descriptions | `choice`, the most probable name |
| `score` | Rate on an ordered scale | Array of levels, lowest first | `score`, the expected level |
| `noul` | Answer true or false | Optional descriptions of `true` and `false` | `noul`, the probability of true |

`choice` and `score` answers also carry `probabilities` and `confidence`. [Protocol v1](https://github.com/skyoo2003/krite/blob/main/docs/protocol/v1.md) lists every field, limit, and error.

## Results

Krite is `TBD` until the final model is trained and measured. The release gate will be set with those results. The numbers for the other models are published scores from the [Decision Index](https://huggingface.co/spaces/multimodalart/jev-decision-index) 0.4.1 (data of 2026-12-21), not measurements by this project. Their other cells are `TBD` until they are measured.

| Metric | Better | `Krite-1.0-0.15B` | Jev 1.16 | Laya | Kev-0.8B |
|---|---|---:|---:|---:|---:|
| Decision Index, Full score | higher | TBD | 66.25 | 9.21 | 16.30 |
| Decision Index, public score | higher | TBD | 64.57 | 6.19 | 16.78 |
| Knowledge & Reasoning (11 benchmarks) | higher | TBD | 60.54 | 2.90 | 6.97 |
| Language Understanding (9 benchmarks) | higher | TBD | 63.30 | 10.05 | 14.23 |
| Retrieval & Classification (6 benchmarks) | higher | TBD | 65.75 | 7.15 | 22.13 |
| Tools & Automation (5 benchmarks) | higher | TBD | 79.90 | 5.82 | 35.52 |
| Arts & Human Taste (6 benchmarks) | higher | TBD | 47.88 | 3.47 | 3.80 |
| Calibration error (ECE) | lower | TBD | 0.088 | 0.140 | 0.040 |
| Brier score | lower | TBD | 0.343 | 0.721 | 0.604 |
| Option-order flip rate | lower | TBD | TBD | TBD | TBD |
| Question interference, max deviation | lower | TBD | TBD | TBD | TBD |
| Latency, cold state, 1 question, p50 | lower | TBD | TBD | TBD | TBD |
| Latency, warm state, 1 question, p50 | lower | TBD | TBD | TBD | TBD |
| Throughput, warm state, 30 questions | higher | TBD | TBD | TBD | TBD |

- **Decision Index.** It is the community leaderboard for Jev-like models. The public score is a weighted average of 37 benchmarks in five areas after a correction for chance, so 0 is random guessing and 100 is perfect. The Full score comes from private tests that only the leaderboard's maintainers run.
- **Calibration.** ECE and Brier score come from the same leaderboard. It computes them on 32 benchmarks, or 31 for Jev.
- **Models.** [Laya](https://github.com/NandhaKishorM/laya) is the English checkpoint with 421M parameters. [Kev-0.8B](https://github.com/jaredpalmer/kev) is the leaderboard entry "Kev 0.8B r15". Jev 1.16 is TypeSafe's hosted API.
- **Order, interference, and speed.** The [benchmark spec](https://github.com/skyoo2003/krite/blob/main/docs/benchmark-spec.md) defines these measurements.

<details>
<summary><b>All 37 public Decision Index benchmarks</b></summary>

These are raw scores from 0 to 1, before the correction for chance. An unanswered request counts as wrong. Source: [Decision Index 0.4.1](https://huggingface.co/spaces/multimodalart/jev-decision-index).

| Area | Benchmark | Metric | `Krite-1.0-0.15B` | Jev 1.16 | Laya | Kev-0.8B |
|---|---|---|---:|---:|---:|---:|
| Knowledge & Reasoning | GPQA Diamond | Accuracy | TBD | 0.755 | 0.276 | 0.332 |
| Knowledge & Reasoning | GSM8K | Accuracy | TBD | 0.861 | 0.169 | 0.190 |
| Knowledge & Reasoning | ChessBench | Accuracy | TBD | 0.176 | 0.077 | 0.079 |
| Knowledge & Reasoning | MuSR | Accuracy | TBD | 0.666 | 0.432 | 0.489 |
| Knowledge & Reasoning | SATA-Bench | Exact match | TBD | 0.341 | 0.003 | 0.090 |
| Knowledge & Reasoning | CRUXEval | Accuracy | TBD | 0.865 | 0.402 | 0.377 |
| Knowledge & Reasoning | CLadder | Accuracy | TBD | 0.899 | 0.529 | 0.505 |
| Knowledge & Reasoning | HLE | Accuracy | TBD | 0.198 | 0.140 | 0.138 |
| Knowledge & Reasoning | MMLU-Pro | Accuracy | TBD | 0.849 | 0.136 | 0.223 |
| Knowledge & Reasoning | BBH | Accuracy | TBD | 0.943 | 0.341 | 0.414 |
| Knowledge & Reasoning | WinoGrande | Accuracy | TBD | 0.912 | 0.505 | 0.528 |
| Language Understanding | ContractNLI | Macro-F1 | TBD | 0.742 | 0.287 | 0.409 |
| Language Understanding | ANLI | Macro-F1 | TBD | 0.785 | 0.487 | 0.336 |
| Language Understanding | HellaSwag | Accuracy | TBD | 0.945 | 0.331 | 0.429 |
| Language Understanding | ACOS | F1 per review | TBD | 0.278 | 0.035 | 0.099 |
| Language Understanding | FinEntity | Macro-F1 | TBD | 0.888 | 0.610 | 0.714 |
| Language Understanding | iSarcasmEval | F1, sarcastic class | TBD | 0.556 | 0.149 | 0.199 |
| Language Understanding | VAST | Macro-F1 | TBD | 0.763 | 0.405 | 0.406 |
| Language Understanding | NLI4CT | Macro-F1 | TBD | 0.870 | 0.477 | 0.559 |
| Language Understanding | RAGTruth | F1, hallucinated class | TBD | 0.752 | 0.488 | 0.462 |
| Retrieval & Classification | BANKING77 † | Macro-F1 | TBD | 0.804 | 0.143 | 0.776 |
| Retrieval & Classification | CLINC150 † | Macro-F1 | TBD | 0.909 | 0.032 | 0.150 |
| Retrieval & Classification | BRIGHT | nDCG@10 | TBD | 0.482 | 0.199 | 0.318 |
| Retrieval & Classification | Amazon ESCI | Macro-F1 | TBD | 0.565 | 0.244 | 0.229 |
| Retrieval & Classification | PhishNChips | Accuracy | TBD | 0.849 | 0.501 | 0.516 |
| Retrieval & Classification | HoVer | Accuracy | TBD | 0.819 | 0.557 | 0.510 |
| Tools & Automation | BFCL | Exact match | TBD | 0.976 | 0.381 | 0.705 |
| Tools & Automation | ToolRet | nDCG@10 | TBD | 0.658 | 0.127 | 0.517 |
| Tools & Automation | API-Bank | Accuracy | TBD | 0.870 | 0.114 | 0.437 |
| Tools & Automation | Home appliances | Exact match | TBD | 0.773 | 0.000 | 0.000 |
| Tools & Automation | When2Call | Accuracy | TBD | 0.801 | 0.119 | 0.432 |
| Arts & Human Taste | BPoMP | Accuracy | TBD | 0.939 | 0.514 | 0.470 |
| Arts & Human Taste | Humicroedit | Accuracy | TBD | 0.606 | 0.472 | 0.509 |
| Arts & Human Taste | POP909 | Accuracy | TBD | 0.350 | 0.047 | 0.014 |
| Arts & Human Taste | cfcolor | Accuracy | TBD | 0.655 | 0.509 | 0.536 |
| Arts & Human Taste | Habermas | Accuracy | TBD | 0.468 | 0.334 | 0.334 |
| Arts & Human Taste | New Yorker | Accuracy | TBD | 0.920 | 0.271 | 0.278 |

</details>

<details>
<summary><b>Other benchmarks that Jev-like projects report</b></summary>

| Benchmark | Metric | `Krite-1.0-0.15B` | Jev 1.16 | Laya | Kev-0.8B |
|---|---|---:|---:|---:|---:|
| typed-decisions | Accuracy | TBD | TBD | TBD | TBD |
| AG News | Accuracy | TBD | TBD | TBD | TBD |
| DAIR Emotion | Accuracy | TBD | TBD | TBD | TBD |
| BoolQ † | Accuracy | TBD | TBD | TBD | TBD |
| MMLU | Accuracy | TBD | 0.922 | 0.307 | 0.457 |
| Prompt injections | Accuracy | TBD | TBD | TBD | TBD |
| SST-5 | QWK | TBD | TBD | TBD | TBD |
| Amazon Reviews, 6 languages | QWK | TBD | TBD | TBD | TBD |
| MASSIVE intent, 10 languages † | Accuracy | TBD | TBD | TBD | TBD |
| XNLI, 8 languages | Accuracy | TBD | TBD | TBD | TBD |

The MMLU scores also come from the [Decision Index 0.4.1](https://huggingface.co/spaces/multimodalart/jev-decision-index), which reports MMLU outside its index. QWK is quadratic weighted kappa, the agreement with the true level on an ordered scale.

</details>

† The Krite training mixture includes this dataset's train split, so the result is not zero-shot.

## How it works

```text
state ──► state encoder ──► state memory (cached across requests)
                                 │
question + candidate ──► decision tower ──► shared scorer ──► softmax ──► calibration ──► answer
```

The encoder never sees the questions, and candidates never attend to each other. [docs/architecture.md](https://github.com/skyoo2003/krite/blob/main/docs/architecture.md) defines the terms and the invariants that follow from this design.

## Packages

| Package | Registry | Content |
|---|---|---|
| [`krite-cli`](https://crates.io/crates/krite-cli) | crates.io | The `krite` binary: `krite serve`, `krite bench-encoder`, `krite bench-decide`. |
| [`krite-server`](https://crates.io/crates/krite-server) | crates.io | axum router for `POST /v1/systemone`. |
| [`krite-candle`](https://crates.io/crates/krite-candle) | crates.io | `CandleBackend`: the late-interaction decision tower on mmBERT, Metal or CPU. |
| [`krite-runtime`](https://crates.io/crates/krite-runtime) | crates.io | `Backend` trait, request pipeline, state cache, per-bucket calibration. |
| [`krite-core`](https://crates.io/crates/krite-core) | crates.io | Protocol v1 request/response/error types, validation, canonical state string. No ML dependencies. |
| [`krite`](https://pypi.org/project/krite/) | PyPI | Python binding: the runtime in process, `Krite(model).decide(request)`. |
| [`krite-bench`](https://pypi.org/project/krite-bench/) | PyPI | Benchmark harness for any `/v1/systemone` engine. |
| [`krite-train`](https://pypi.org/project/krite-train/) | PyPI | Training, export, and study code (torch). |
| `Krite-1.0-0.15B` | Hugging Face, after training | Model directory for `krite serve --model`. |

## Documentation

| Document | Content |
|---|---|
| [docs/architecture.md](https://github.com/skyoo2003/krite/blob/main/docs/architecture.md) | Terms and model design |
| [docs/protocol/v1.md](https://github.com/skyoo2003/krite/blob/main/docs/protocol/v1.md) | Request, response, limits, errors |
| [docs/runtime.md](https://github.com/skyoo2003/krite/blob/main/docs/runtime.md) | Runtime, caches, limits, measurements |
| [docs/benchmark-spec.md](https://github.com/skyoo2003/krite/blob/main/docs/benchmark-spec.md) | How engines are measured |
| [docs/baselines.md](https://github.com/skyoo2003/krite/blob/main/docs/baselines.md) | Baseline engines and their results |
| [docs/training-data.md](https://github.com/skyoo2003/krite/blob/main/docs/training-data.md) | Training sources, licenses, release rules |

## License

Apache-2.0. The Candle encoder code is adapted from candle-transformers (MIT OR Apache-2.0).
