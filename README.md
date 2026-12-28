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

Every value is `TBD` until the final model is trained and measured. The release gate will be set with those results.

| Metric | Better | `Krite-1.0-0.15B` | Jev | Laya | cbjev | Kev-0.8B | SemIf (Qwen3-0.6B) |
|---|---|---:|---:|---:|---:|---:|---:|
| Decision Index, Full score | higher | TBD | TBD | TBD | TBD | TBD | TBD |
| Decision Index, public score | higher | TBD | TBD | TBD | TBD | TBD | TBD |
| Knowledge & Reasoning (11 benchmarks) | higher | TBD | TBD | TBD | TBD | TBD | TBD |
| Language Understanding (9 benchmarks) | higher | TBD | TBD | TBD | TBD | TBD | TBD |
| Retrieval & Classification (6 benchmarks) | higher | TBD | TBD | TBD | TBD | TBD | TBD |
| Tools & Automation (5 benchmarks) | higher | TBD | TBD | TBD | TBD | TBD | TBD |
| Arts & Human Taste (6 benchmarks) | higher | TBD | TBD | TBD | TBD | TBD | TBD |
| Calibration error (ECE) | lower | TBD | TBD | TBD | TBD | TBD | TBD |
| Brier score | lower | TBD | TBD | TBD | TBD | TBD | TBD |
| Option-order flip rate | lower | TBD | TBD | TBD | TBD | TBD | TBD |
| Question interference, max deviation | lower | TBD | TBD | TBD | TBD | TBD | TBD |
| Latency, cold state, 1 question, p50 | lower | TBD | TBD | TBD | TBD | TBD | TBD |
| Latency, warm state, 1 question, p50 | lower | TBD | TBD | TBD | TBD | TBD | TBD |
| Throughput, warm state, 30 questions | higher | TBD | TBD | TBD | TBD | TBD | TBD |

- **Decision Index.** The [Decision Index](https://huggingface.co/spaces/multimodalart/jev-decision-index) is the community leaderboard for Jev-like models. This table follows edition 0.4.1. The public score averages 37 benchmarks in five areas after a correction for chance. The Full score comes from private tests that only the leaderboard's maintainers run.
- **Models.** [Laya](https://github.com/NandhaKishorM/laya), [cbjev](https://github.com/tomek7667/cbjev), [Kev-0.8B](https://github.com/jaredpalmer/kev), and [SemIf](https://github.com/TheoLeeCJ/SemIf-OpenJev) are open and run on the same machine as Krite. Jev is TypeSafe's hosted API, so its latency includes the network.
- **Method.** The [benchmark spec](https://github.com/skyoo2003/krite/blob/main/docs/benchmark-spec.md) defines the calibration, order, interference, and speed measurements.

<details>
<summary><b>All 37 public Decision Index benchmarks</b></summary>

| Area | Benchmark | Metric | `Krite-1.0-0.15B` | Jev | Laya | cbjev | Kev-0.8B | SemIf (Qwen3-0.6B) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Knowledge & Reasoning | GPQA Diamond | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| Knowledge & Reasoning | GSM8K | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| Knowledge & Reasoning | ChessBench | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| Knowledge & Reasoning | MuSR | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| Knowledge & Reasoning | SATA-Bench | Exact match | TBD | TBD | TBD | TBD | TBD | TBD |
| Knowledge & Reasoning | CRUXEval | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| Knowledge & Reasoning | CLadder | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| Knowledge & Reasoning | HLE | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| Knowledge & Reasoning | MMLU-Pro | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| Knowledge & Reasoning | BBH | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| Knowledge & Reasoning | WinoGrande | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| Language Understanding | ContractNLI | Macro-F1 | TBD | TBD | TBD | TBD | TBD | TBD |
| Language Understanding | ANLI | Macro-F1 | TBD | TBD | TBD | TBD | TBD | TBD |
| Language Understanding | HellaSwag | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| Language Understanding | ACOS | F1 per review | TBD | TBD | TBD | TBD | TBD | TBD |
| Language Understanding | FinEntity | Macro-F1 | TBD | TBD | TBD | TBD | TBD | TBD |
| Language Understanding | iSarcasmEval | F1, sarcastic class | TBD | TBD | TBD | TBD | TBD | TBD |
| Language Understanding | VAST | Macro-F1 | TBD | TBD | TBD | TBD | TBD | TBD |
| Language Understanding | NLI4CT | Macro-F1 | TBD | TBD | TBD | TBD | TBD | TBD |
| Language Understanding | RAGTruth | F1, hallucinated class | TBD | TBD | TBD | TBD | TBD | TBD |
| Retrieval & Classification | BANKING77 † | Macro-F1 | TBD | TBD | TBD | TBD | TBD | TBD |
| Retrieval & Classification | CLINC150 † | Macro-F1 | TBD | TBD | TBD | TBD | TBD | TBD |
| Retrieval & Classification | BRIGHT | nDCG@10 | TBD | TBD | TBD | TBD | TBD | TBD |
| Retrieval & Classification | Amazon ESCI | Macro-F1 | TBD | TBD | TBD | TBD | TBD | TBD |
| Retrieval & Classification | PhishNChips | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| Retrieval & Classification | HoVer | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| Tools & Automation | BFCL | Exact match | TBD | TBD | TBD | TBD | TBD | TBD |
| Tools & Automation | ToolRet | nDCG@10 | TBD | TBD | TBD | TBD | TBD | TBD |
| Tools & Automation | API-Bank | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| Tools & Automation | Home appliances | Exact match | TBD | TBD | TBD | TBD | TBD | TBD |
| Tools & Automation | When2Call | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| Arts & Human Taste | BPoMP | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| Arts & Human Taste | Humicroedit | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| Arts & Human Taste | POP909 | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| Arts & Human Taste | cfcolor | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| Arts & Human Taste | Habermas | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| Arts & Human Taste | New Yorker | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |

</details>

<details>
<summary><b>Other benchmarks that Jev-like projects report</b></summary>

| Benchmark | Metric | `Krite-1.0-0.15B` | Jev | Laya | cbjev | Kev-0.8B | SemIf (Qwen3-0.6B) |
|---|---|---:|---:|---:|---:|---:|---:|
| typed-decisions | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| AG News | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| DAIR Emotion | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| BoolQ † | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| MMLU | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| Prompt injections | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| SST-5 | QWK | TBD | TBD | TBD | TBD | TBD | TBD |
| Amazon Reviews, 6 languages | QWK | TBD | TBD | TBD | TBD | TBD | TBD |
| MASSIVE intent, 10 languages † | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| XNLI, 8 languages | Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |

QWK is quadratic weighted kappa, the agreement with the true level on an ordered scale.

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
