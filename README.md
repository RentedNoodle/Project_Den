<div align="center">

# Project Den

</div>

> [!IMPORTANT]
> **Project Den is under active development and has not been released.**
> Public availability is limited to our engine build/source work linked below; the integrated companion/application is not a public release.

<div align="center">

**A local-first framework for persistent AI companions.**

Bring your own model. Bring your own persona. Den is being built as a persistent state layer: memory that lasts, identity with continuity, relationships that develop, and a runtime that carries a companion's state between conversations.

[![License](https://img.shields.io/badge/License-BSD--3--Clause-blue?style=flat-square)](LICENSE)
[![Model](https://img.shields.io/badge/Hugging%20Face-Qwen3.8--27B%20OrcaRouter-yellow?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/RentedNoodle/Qwen3.8-27B-OrcaRouter-GSQ-RCO-IQ3_XXS-Uncensored)
[![Engine](https://img.shields.io/badge/engine-den__llama.cpp-1f6feb?style=flat-square)](https://github.com/RentedNoodle/den_llama.cpp)
[![Platform](https://img.shields.io/badge/platform-Blackwell%20sm__120a-76b900?style=flat-square&logo=nvidia&logoColor=white)](https://en.wikipedia.org/wiki/Blackwell_(GPU_architecture))
[![Status](https://img.shields.io/badge/status-under%20development%20%C2%B7%20unreleased-orange?style=flat-square)](#public-availability)

<sub>
<a href="#vision">Vision</a> &middot;
<a href="#current-state">Current state</a> &middot;
<a href="#public-availability">Public availability</a> &middot;
<a href="#next-priorities">Next priorities</a> &middot;
<a href="#engine-and-reference-hardware">Engine</a> &middot;
<a href="#architecture">Architecture</a> &middot;
<a href="#memory-and-affect">Memory and affect</a> &middot;
<a href="#technical-references">References</a>
</sub>

</div>

---

## Vision

Den is being built so a companion can remain a recognizable individual across time.

The purpose is persistent individuality: self-continuity, a coherent identity and stable preferences, meaningful memory of shared experience, initiative and follow-through, and a reciprocal presence through voice and eventually an avatar. The language model is one component. The state layer is what lets the same individual return, remember, change from experience, and continue rather than restart.

The target is local hardware: one consumer GPU, offline, with the reasoner and companion state co-resident. That constraint drives the engineering: quantized KV, speculative decoding, careful residency, and a runtime that treats memory and compute as scarce.

## Current state

Den is in active private development. The integrated companion is a prototype, running daily on a single 16 GB consumer GPU. Status below is as of 2026-12-19.

**Implemented in private development**

- **Identity anchor.** An immutable core identity record (soul card). Affect and state modulate behavior around it; they never rewrite it.
- **Affective substrate.** Six neuromodulators (dopamine, serotonin, acetylcholine, norepinephrine, oxytocin, cortisol) feeding a PAD core (pleasure, arousal, dominance). Event-driven, not clock-driven: silence does not move her; appraised events do. Lazy decay-on-read returns the system to its resting set-point. Off / minimal / full switch.
- **Event appraisal.** Each public turn is appraised by a local model pass for what the operator's message expresses toward the companion (praise, affection, insult, threat, repair, win, criticism, fatigue) with a deterministic lexical safety net. Turn outcomes (tool success/failure) feed back into the same substrate.
- **State of Thought.** A four-dimensional dynamics state (dispersion, velocity, directional consistency, instability) that sets the thinking budget and the evidence budget for the turn.
- **Global workspace and psyche.** Competing candidates for attention; one committed focus is broadcast and observed per turn, with an append-only record of whether the focus reached the prompt.
- **Claustrum binding layer.** A synchrony hub over the workspace streams (Kuramoto phase coherence). Coherent streams ignite and broadcast; the winning broadcast feeds a sparse logit-bias steer into the engine, alongside a state-conditioned attention field.
- **Deliberation pre-pass.** On personal/emotional turns, a private "person read" runs before the visible reply: what was said, what is actually being asked, what is known, what is needed, what she thinks, what she wants to say, how to say it. Only a compact private brief reaches the reply; the raw read is never shown.
- **Memory.** Durable conversation and fact journals, an append-only continuity ledger, per-person relationship vectors (trust, warmth, familiarity, and related dimensions), theory-of-mind beliefs per person, narrative self-chapters, an autobiography of her own decisions, and a reflection channel for idle inner life. Records are model-agnostic; the index is rebuildable.
- **Cognitive control modules.** Ranked values with conflict resolution, an emotional-regulation overlay (bounded strategy choice over the live PAD, never a substrate write), grounding checks for unbacked specifics, metacognitive calibration, tool-outcome metrics, an agency loop, and present-situation tracking.
- **Voice, vision, and output paths.** TTS and ASR paths, image and vision handling, and our own GPU OCR service (window capture + TensorRT). Tested in the private development build.
- **Avatar and garment tooling.** Blender authoring and Unity/VRChat bind-and-verify pipeline for avatars and garments, with the PC base avatar as the reference standard and Quest variants checked for parity.
- **Engine hooks.** Hidden-state capture (final hidden, for the lens/telemetry), state-conditioned logit bias, and prefix-cache-aware tool/turn wire parity.

**In progress**

- Experience-driven layered persona and solidification. The core anchor and the substrate exist; the full proposal/approval path for self-proposed preferences and traits is not complete.
- Initiative and follow-through across sessions.
- Real-model, long-run identity, continuity, and affect evaluation on the live prototype.
- Avatar rig runtime (Karakuri / `.kark`) and its live wiring to the companion's state.
- Memory consolidation and unification of the continuity ledger with the older memory subsystems. A full consolidation policy is deferred.
- Offline knowledge indexing. The corpus is downloaded; indexing is partial and retrieval is not complete.
- `.den` engine line (private): paged/long-context work, expert placement, and speculative-decode tuning.
- Engine `build2.1` (public GGUF line), behind default-off flags and a no-regression gate.

**Planned**

- A public companion runtime, after a future release decision.
- Encrypted private store integrated at runtime.
- A learned claustrum model. The binding/integration role is currently a deterministic Python hub; a dedicated small model remains a research direction.
- Open-ended generation heads (diffusion, 3D).

## Public availability

- **Engine source and build instructions:** [den_llama.cpp](https://github.com/RentedNoodle/den_llama.cpp). The stable reference is `build2` at commit `abd589d4cf6d4d2d221b9532d3861fadbdb7b046`; `build2.1` is the next line. No downloadable binary assets are currently published on GitHub.
- **This repository:** public design, architecture, and specification documents.
- **Reference model:** [Qwen3.8-27B OrcaRouter on Hugging Face](https://huggingface.co/RentedNoodle/Qwen3.8-27B-OrcaRouter-GSQ-RCO-IQ3_XXS-Uncensored). Weights are a separate artifact and are not stored in the engine repository.
- **Companion application and runtime:** not public. This includes the private `.den` engine line (`den-infer`), the harness, and the companion state.

## Next priorities

1. Complete the experience-driven persona and continuity behavior, including the operator-gated solidification path.
2. Run a real-model, long-run identity, continuity, and affect evaluation on the live prototype.
3. Finish memory subsystem unification and define the consolidation policy.
4. Finish the offline knowledge index and cut over only after verification.
5. Rig and wire the avatar (Karakuri / `.kark`), then connect voice and visual presence.
6. Advance the public GGUF engine to `build2.1` behind the no-regression gate.
7. Decide whether and when to publish the companion runtime.

Priority order, not a schedule. No release date is announced.

## Engine and reference hardware

The public engine is a Blackwell-native [llama.cpp](https://github.com/ggml-org/llama.cpp) fork for long-context GGUF inference on one 16 GB card. Its stable line is `build2`; `build2.1` is next. Historical `build3` is regressed and superseded, and experimental branches are separate. See the [engine README](https://github.com/RentedNoodle/den_llama.cpp#readme) for branch status, features, build commands, and historical measurements.

Reference target: NVIDIA RTX 5070 Ti, GB203, `sm_120a`, 16 GB; Windows with CUDA 13.x; Ryzen 7 7800X3D, 32 GB DDR5. Reference GGUF model: Qwen3.8-27B, dense, IQ3_XXS, with an in-model MTP head. `build2` measured about 196K tokens of context capacity; capacity is not recall, and recall is measured separately. Historical benchmark conditions are published in the [engine benchmarks](https://github.com/RentedNoodle/den_llama.cpp#benchmarks); they are reference-machine results, not integrated-companion performance.

The private development line uses a separate in-house engine, `den-infer` (the `.den` line), serving a Qwen4-35B-A3B MoE model with NVFP4 KV cache, 131072-token context, MTP speculative decoding, vision, and host expert staging. It is not released.

## Architecture

The private prototype (December 2026) is a language model wrapped in a stateful cognitive layer, all running locally:

```mermaid
flowchart TD
    IN["Operator turn"] --> APP["APPRAISAL: appraised events -> neuromodulator substrate (PAD)"]
    APP --> WS["WORKSPACE + CLAUSTRUM: candidates compete; coherence gates ignition; one focus broadcasts"]
    WS --> COG["COGNITION: State of Thought, values, narrative, identity, agency, social reasoning"]
    WS --> MEM["MEMORY: episodes, facts, continuity ledger, relationships, beliefs"]
    WS --> AFF["AFFECT: neuromodulators, PAD, regulation overlay"]
    WS --> AGY["AGENCY: drives, goals, choices, initiative"]
    COG & MEM & AFF & AGY --> CTX["CONTEXT + DELIBERATION: bounded selection, private person-read brief, grounding"]
    CTX --> HOOK["ENGINE HOOKS: attention field, ignition logit bias, hidden-state lens"]
    HOOK --> CORE["NEURAL CORE: Qwen4-35B-A3B MoE, MTP speculative decode, vision"]
    CORE --> RT["DEN ENGINE RUNTIME: den-infer, NVFP4 KV, 131K context, prefix cache"]
    RT --> OUT["Reply"]
    OUT --> FB["OUTCOME: tool results and appraisal -> events"] --> APP
```

This is the live private architecture; implementation status is in Current state. The older engineering view is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) (dated 2026-10-10, pre-dating the current stack); component specifications are in [`docs/specs/`](docs/specs/); the long-form direction is in [`docs/PROJECT_DEN_VISION.md`](docs/PROJECT_DEN_VISION.md); the long-range [`docs/ROADMAP.md`](docs/ROADMAP.md) is historical, and this README's Current state is authoritative.

## System shape

The private runtime is a local service stack around one engine.

- **Event spine:** typed, durable records with deterministic replay where eligible; private turns are excluded from durable public state.
- **Capability broker:** scoped tool access, operator controls and audit records; isolation and permission handling continue to be developed and tested.
- **Memory service:** consolidation and retrieval hooks over durable records.
- **VRAM arbiter:** engine-side startup planning and residency budget that degrades cleanly instead of failing on out-of-memory.
- **Governor:** inspects generations and can intervene before output is committed; token and reasoning budgets are set from turn state.

Cognitive tiers:

- **Cortex:** the primary language model. The public GGUF line's reference model is Qwen3.8-27B dense; the private prototype runs Qwen4-35B-A3B MoE on `den-infer`.
- **MTP head, in-model:** speculative decoding. Public engine implementation.
- **Claustrum:** deterministic Python binding hub in the private prototype (Kuramoto phase coherence over workspace streams, ignition steering via logit bias). A learned small model remains a research direction.
- **Harness:** Python runtime beside the engine: streaming turns, tool loop, prompt and context assembly, the cognitive modules above, and the voice/avatar wire.

## Memory and affect

- **Event state:** eligible public events are appended to a durable continuity ledger and journals, and replayed. Private working context is ephemeral. Unifying the continuity ledger with the legacy memory subsystems is ongoing.
- **Memory service:** episodic and semantic records, provenance, decay, and model-agnostic local storage (Markdown/JSONL truth plus a rebuildable index).
- **Consolidation:** a full memory consolidation policy is deferred. Current hooks are not complete consolidation.
- **Affect:** six neuromodulators feed a numeric PAD state with lazy decay-on-read; events from appraisal and turn outcomes move it, and time relaxes it back to baseline. A bounded regulation overlay chooses a coping strategy without mutating the raw substrate. Local visualization exists in the private build.
- **Research, not defaults:** Walsh-Hadamard memory compression and tensor-core heatmap compositing are research experiments. They are not current defaults, and no performance or retrieval benefit is claimed. Retrieval reranking from those layers remains off.

## Technical references

Den is built on and informed by open work. These are references and lineage, not a claim that every mechanism is integrated.

**Foundation:** [llama.cpp](https://github.com/ggml-org/llama.cpp) (ggml, CUDA backend, base engine), [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) (expert offload, speculative decode, MXFP4/NVFP4 lineage), [Qwen3.8](https://github.com/QwenLM/Qwen3.8) (model architecture), [ISTA-DASLab](https://github.com/IST-DASLab) (GSQ + RCO quantization).

**KV, quantization, and prediction:** [BeeLlama](https://github.com/Anbeeld/beellama.cpp), [Lobo](https://github.com/alectodescent/lobo-qwen38-16gb), [NInfer](https://github.com/Neroued/ninfer), [unsloth](https://github.com/unslothai/unsloth), [KVMem](https://github.com/1314521gjy/ninfer-fusion-kvmem), [adaptive-kv-streaming](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming).

**Speculative decode and MoE:** [gem16](https://github.com/Danmoreng/gem16), [Strata](https://github.com/Niko1221/Strata), [z-lab DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2), [PrismML Bonsai](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf), [ProCreations DFlash2](https://huggingface.co/ProCreations/Ternary-Bonsai-2-27B-DFlash2).

**Kernels and hardware:** [CUTLASS](https://github.com/NVIDIA/cutlass), [sass-king](https://github.com/florianmattana/sass-king), [NVIDIA Optical Flow SDK](https://github.com/NVIDIA/NVIDIAOpticalFlowSDK), [vcpkg](https://github.com/microsoft/vcpkg).

**Local speech:** [qwentts.cpp](https://github.com/ServeurpersoCom/qwentts.cpp), [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR), [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS), [audio.cpp](https://github.com/0xShug0/audio.cpp), [qwen3-asr.cpp](https://github.com/predict-woo/qwen3-asr.cpp), [qwen-asr](https://github.com/antirez/qwen-asr), [faster-qwen3-tts](https://github.com/andimarafioti/faster-qwen3-tts), [qwen3-tts.cpp](https://github.com/predict-woo/qwen3-tts.cpp), [qwen3_asr_rs](https://github.com/second-state/qwen3_asr_rs).

**Vision and OCR:** [RapidOCR](https://github.com/RapidAI/RapidOCR), [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), [Tesseract](https://github.com/tesseract-ocr/tesseract).

**Cognition and research:** [Global-Workspace-Agents](https://github.com/giansha/Global-Workspace-Agents), [State-of-Thought](https://github.com/GongZhiren/State-of-Thought) (arXiv 2609.16055), [Generative Agents](https://github.com/joonspk-research/generative_agents), [Project NOMAD](https://github.com/crosstalk-solutions/project-nomad). Claustrum binding follows the synchrony literature (GASPnet, arXiv 2507.16674; Atilgan, Lazarte & Packer, *Nat. Commun.* 16:10767, 2025).

## License

BSD 3-Clause. See [`LICENSE`](LICENSE).

## Snapshots

After a branch-to-tag migration, regenerate `TAGS.md`; it is the only readable index of tagged
snapshots. Tags are the record - a deleted branch is recoverable with `git fetch --tags` then
`git checkout backup/<name>`, but only if the tag list is written down somewhere a human reads.
