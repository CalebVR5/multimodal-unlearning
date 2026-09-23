# Cross Modal Residual Knowledge After Vision Language Model Unlearning
## A controlled study of modality specific forgetting and reactivation
**Research proposal | Multimodal machine learning | Ten week project**

---

### Project Concept and Main Idea

**Main research question.** When a vision-language model is instructed to forget a fact through one modality, does that knowledge disappear from the model, or does it remain accessible through another modality and become easy to restore?

Vision-language models combine an image encoder, a language model, and cross-modal projection or fusion layers. This creates several possible storage and retrieval routes for the same fact. For example, a model may recognize a symbol from an image, recall an associated name from text, or infer an attribute only when the image and prompt appear together. A successful unlearning evaluation often tests the same type of prompt used during forgetting. That can show that a response has been suppressed without establishing whether the underlying association has been removed from every route.

This project will build a controlled audit of modality-specific forgetting. I will create a small benchmark of fictitious entities, each defined by a distinctive visual card and several textual facts such as a name, role, and location. The entities will be artificial so that the experiment has exact ground truth and does not handle real personal data. A compact open vision-language model, preferably Qwen2.5-VL-3B-Instruct or a smaller compatible model, will first learn these associations through parameter-efficient fine-tuning. A held-out group of entities will then be designated for forgetting.

The core experiment will separate both the evidence used for unlearning and the model components that are updated. Conditions will include visual-only forget examples, text-only forget examples, and paired image-text examples, applied through vision-side, language-side, or joint adapters when computationally feasible. Each resulting model will be tested through multiple access routes: image-to-name, name-to-attribute, image-to-attribute, paraphrased prompts, visually altered cards, and related but retained entities. The result will be a modality-transfer matrix showing where forgetting succeeds, where knowledge leaks across modalities, and where collateral damage occurs.

To distinguish genuine removal from output suppression, I will add a small reactivation test. After unlearning, the model will receive a limited number of training examples through the opposite modality. Faster recovery than a matched model learning the fact from scratch will count as evidence that a reusable representation survived. Direct answer accuracy on forgotten facts will be the primary leakage measure. Retained-fact accuracy, general multimodal performance, malformed or hallucinatory responses, and the number of examples or update steps required for recovery will measure utility and persistence. Results will be averaged across entities and random seeds, with paired bootstrap confidence intervals by entity.

This is a research project. Its expected contribution is not a new unlearning algorithm, but a reproducible evaluation protocol that separates visual, textual, and cross-modal residual knowledge. A positive result would identify systematic asymmetries, such as visual forgetting that leaves text retrieval intact. A negative result would still bound the conditions under which tested methods appear to remove a deliberately learned multimodal association. Either outcome would clarify what it means for a multimodal model to have actually forgotten.

---

### Relevant Resources and Background

1. **Lin et al. 2026** *On the Robustness of Machine Unlearning for Vision Language Models* arXiv 2605.26992. Introduces a taxonomy of VLM unlearning and shows that forgotten knowledge can return under contextual prompting or retraining. It motivates treating reactivation as evidence of shallow suppression.
2. **Jia et al. 2026** *Object Hallucination Free Reinforcement Unlearning for Vision Language Models* arXiv 2605.08031. Argues that decoder-focused methods may leave visual representations intact and proposes vision-encoder unlearning that avoids object hallucination. It provides a strong vision-side comparison and relevant failure metric.
3. **Wang et al. 2026** *Null Space Constrained Contrastive Visual Forgetting for MLLM Unlearning* arXiv 2605.05909. Targets visual knowledge while preserving textual and retained visual knowledge. Its explicit separation of modalities motivates testing whether visual forgetting transfers to text and cross-modal queries.
4. **Ranjan et al. 2026** *RAZOR Ratio Aware Layer Editing for Targeted Unlearning in Vision Transformers and Diffusion Models* arXiv 2603.14819. Selects layers and attention heads according to their forgetting-versus-retention contribution. It supports the idea that the location of an update matters and supplies a component-selective baseline if resources permit.

---

### Research Gap and Experimental Scope

The 2026 literature establishes three important facts: multimodal knowledge is distributed across interacting components, vision-focused methods can improve targeted forgetting, and apparently forgotten information may be recovered. However, current evaluations usually compare aggregate forgetting and retention scores for a chosen method. They do not provide a controlled map of how the modality used to teach a fact, the modality used to forget it, the component updated during unlearning, and the modality used to test it interact.

The proposed benchmark addresses this gap with synthetic paired facts and a crossed evaluation design. The main analysis will compare matched-modality forgetting with cross-modality leakage. Secondary analyses will test prompt paraphrases, mild visual transformations, and reactivation from the opposite modality. To keep the project feasible, the initial study will use one model, one small adapter-based training method, approximately 20 to 40 entities, and two random seeds. A larger unlearning method such as HFRU, CVF, or RAZOR will be added only after the basic pipeline is stable.

**Primary hypothesis.** Unlearning will be asymmetric: updates confined to the vision side will reduce image-conditioned retrieval more than text-only retrieval, while output-focused language updates will suppress direct answers without removing visual or cross-modal representations.

**Decision rule after the pilot.** If the base model cannot reliably learn and retain at least 85 percent of the synthetic associations, the benchmark size and fact complexity will be reduced before unlearning begins. If full VLM fine-tuning exceeds available memory, the study will use quantized inference with LoRA adapters or a smaller open VLM and will preserve the evaluation design.

---

### Ten Week Execution Plan

| Week | Focus | Milestone |
| :--- | :--- | :--- |
| **1** | Scope and setup | Confirm the closest literature, available GPU memory, model checkpoint, adapter targets, software versions, and evaluation outputs. Reproduce basic VLM inference and one short fine-tuning run. |
| **2** | Controlled data | Create 20 to 40 fictitious entities with visual cards, text facts, paraphrases, altered images, and related retained entities. Freeze train, validation, forget, retain, and test manifests. |
| **3** | Knowledge injection | Fine-tune the base model to learn the synthetic associations. Verify image-to-name, text-to-attribute, and image-to-attribute performance on held-out variants. |
| **4** | Pilot and freeze | Measure baseline variability and confirm at least 85 percent association accuracy. Finalize query templates, decoding, scoring rules, model size, and feasible unlearning conditions. |
| **5** | Unlearning baselines | Implement a simple output-focused or language-side baseline and a vision-side adapter baseline. Tune only on development entities and record forgetting, retention, and runtime. |
| **6** | Transfer matrix | Run visual-only, text-only, and paired forgetting conditions where feasible. Evaluate every model through matched and unmatched modality routes using frozen prompts. |
| **7** | Robustness tests | Test paraphrased questions, mild image transformations, discriminative prompts, and closely related retained entities. Measure hallucination and collateral forgetting. |
| **8** | Reactivation | Fine-tune unlearned models on small batches from the opposite modality. Compare recovery curves with learning-from-scratch and no-unlearning controls. |
| **9** | Analysis | Aggregate results by entity and seed. Compute paired bootstrap intervals, build the modality-transfer matrix, and analyze asymmetry, leakage, retention, and recovery speed. |
| **10** | Write up and release | Complete the report, figures, limitations, and reproducibility checklist. Clean code and archive prompts, manifests, configurations, and model-adapter metadata. |

**Minimum viable result.** A complete modality-transfer matrix for one VLM and two unlearning baselines, with held-out entities, retention controls, and a reactivation curve. Representation probing and a third published method are stretch goals, not requirements.