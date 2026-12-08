# Accent Bias in Speech Recognition: wav2vec 2.0 vs. Whisper

> **Status:** Phase I and Phase II complete. Final submission: code from both pairs, AI interaction records and reflections for both phases, presentation.

## 1. Task

We investigate whether automatic speech recognition (ASR) models behave differently
on different **English accents**, and, if so, how and why.

The assignment has two phases:

| Phase       | Question                               | Constraint                                                      |
|-------------|----------------------------------------|-----------------------------------------------------------------|
| **I**       | How does the model behave?             | **Black-box only.** Use inputs and outputs, no model internals. |
| **II**      | What did the model learn?              | Open the box (representations, attention, gradients). Use at                                                                                                       least two explanation techniques and compare them.             |

**AI4Vis track.** The group is split into two pairs working on the same model and task:
an *AI-aided* pair and a *human-only* pair. The pairs switch roles at the end of Phase I,
and the AI-aided pair keeps a record of its AI use (prompts, accepted/rejected suggestions,
failure patterns, best practices).

### Phase I goal

Go beyond a table of benchmark scores. Show behaviors that aggregate performance hides
and explain them in depth, for example:

- Do errors concentrate in particular accents, speakers, words or clip types?
- Do the two models fail in different ways (substitutions vs. deletions vs. insertions)?
- Does model confidence track correctness equally well for every accent?

### Research questions (draft, to be agreed by the group)

1. [Q1: e.g. WER by accent, controlling for speaker]
2. [Q2: e.g. where do the two models disagree?]
3. [Q3: e.g. is confidence calibrated across accents?]

### Phase II goal

Open the models and explain the Phase I behaviour:

1. Do high-confidence errors and accurate clips occupy different regions of a model's representation space, and in which layers?
2. Where in each model is accent information kept or discarded?
3. Does Whisper attend or react differently on its errors (attention, input saliency)?
4. Can fine-tuning on accented speech change the models' behaviour on unseen speakers?

---

## 2. Models

Both models are open-weight and loaded from Hugging Face, with pinned checkpoints for reproducibility.

|                   | wav2vec 2.0                                                                    | Whisper                                                   |
|-------------------|--------------------------------------------------------------------------------|-----------------------------------------------------------|
| **Checkpoint**    | `facebook/wav2vec2-base-960h`                                                  | `openai/whisper-small`                                    |
| **Developer**     | Meta                                                                           | OpenAI                                                    |
| **Architecture**  | Encoder with CTC head (frame-level predictions, no decoder)                    | Encoder–decoder transformer (autoregressive token                                                                                                                 generation) |
| **Training data** | Self-supervised pretraining, fine-tuned on LibriSpeech 960 h (read audiobooks) | Large, diverse, weakly supervised web audio               |
| **Class in code** | `AutoModelForCTC` + `AutoProcessor`                                            | `WhisperForConditionalGeneration` + `WhisperProcessor`    |

**Why this pair:** same task, very different training data and architecture.
That makes it possible to ask whether narrow training data shows up as accent bias, and
whether the two designs fail differently. Both are open, which keeps Phase II (embeddings,
attention) possible.

**Caveats to state in the report:**
- Models are not size-matched (base vs. small).
- wav2vec2 was fine-tuned on read speech; EdAcc is conversational.
- Whisper's training data is not public.

### Inference settings

- Audio converted to mono, resampled to 16 kHz.
- **Whisper:** English forced (`language="en"`, `task="transcribe"`), greedy decoding
  (`do_sample=False`), `max_new_tokens=200`.
- **wav2vec2:** greedy CTC decoding (argmax per frame).

### Confidence scores (output-level only)

| Model    | Definition                                                                                              |
|----------|---------------------------------------------------------------------------------------------------------|
| Whisper  | Mean log-probability of generated tokens (special tokens excluded).                                     |
| wav2vec2 | Approximate: mean log-probability of tokens on the greedy CTC path (repeats collapsed, blanks dropped). |

The two scores are computed over different units and are **not directly comparable
across models**. Compare within a model across accents.

---

## 3. Dataset

**EdAcc**, the Edinburgh International Accents of English Corpus
(`edinburghcstr/edacc` on Hugging Face), `test` split. Conversational English from
speakers with many different accents, with speaker, L1 and gender metadata.


### Accents included (8)

| Role | Accents |
|---|---|
| **Focus** | Nigerian English |
| **Baseline** | Mainstream US English |
| Others | Kenyan, Ghanaian, Jamaican, Indian, Southern British, Irish |

Other accents in EdAcc (e.g. Italian, Romanian, Indonesian, Catalan, French) were left
out so that the project stays on English varieties. [Confirm this was intentional.]

### Sampling

| Parameter | Value |
|---|---|
| Clips per accent | up to 200 (`N_PER_ACCENT`) |
| Minimum reference length | 3 words (`MIN_REF_WORDS`) |
| Maximum duration | 30 s (`MAX_DURATION_SEC`) |
| Random seed | 42 |

Clips are sampled **per accent**. This balances clip counts, **not speakers**.

### Resulting sample (1,422 clips)

| Accent | Clips | Speakers | Median clips / speaker |
|---|---:|---:|---:|
| Nigerian English | 190 | 5 | 20.0 |
| Kenyan English | 196 | 2 | 98.0 |
| Ghanaian English | 131 | 1 | 131.0 |
| Jamaican English | 194 | 4 | 47.0 |
| Indian English | 198 | 3 | 86.0 |
| Mainstream US English | 179 | 9 | 24.0 |
| Southern British English | 153 | 2 | 76.5 |
| Irish English | 181 | 3 | 67.0 |

> **Known confound:** speakers per accent range from 1 to 9. An "accent effect"
> may really be a speaker effect, so report speaker-level results and uncertainty.

---

## 4. Pipeline

1. Load EdAcc `test` with `Audio(decode=False)`. Inspect metadata without decoding audio.
2. Filter (accent list, ≥3 reference words), sample per accent, apply the duration cap.
3. Load both models and processors.
4. Score every clip with both models. The run saves every 25 clips and can resume.
5. Save results to `edacc_two_model_predictions.csv`.
6. [Analysis: see section 6.]

Runtime: about 4 hours on CPU for 1,422 clips (a GPU runtime is recommended).

### Output columns

`row`, `accent`, `speaker`, `l1`, `gender`, `duration_s`, `reference`,
`whisper_text`, `whisper_mean_logprob`, `wav2vec_text`, `wav2vec_mean_logprob`

> Texts are saved **raw** (no normalization). Normalize case, punctuation and
> disfluency handling consistently on both reference and hypothesis **before** computing WER.

---

## 5. Repository layout

```
.
├── README.md
├── suppl.md                                  # optional: extra figures and findings
├── phase1/
│   ├── AI_aided_accent_bias.ipynb
│   ├── Human_only_accent_bias.ipynb
│   ├── ai_interactions.md                    # Phase I AI record (Pair A)
│   └── ai_reflection_midpoint.md
├── phase2/
│   ├── Accent_ASR_Research_Agent.ipynb       # AI-aided pair (Pair B)
│   ├── phase2_human_pair_revised.ipynb       # human-only pair (Pair A), final version
│   ├── Human_pair_phase_2.ipynb              # human-only pair, first version
│   ├── ai_interactions_phase2.md             # Phase II AI record (both pairs)
│   └── ai_reflection_phase2.md               # final reflection
├── data/
│   ├── edacc_two_model_predictions.csv       # Phase I raw predictions
│   ├── edacc_asr_results.csv                 # Phase I per-clip metrics (Phase II input)
│   └── edacc_acoustic_features.csv
└── results/
    ├── phase2_outputs/                       # human-only pair: figures and CSV files
    └── finetuning/                           # AI-aided pair: evaluation CSV files and report
```

[Adjust the paths to match the repository.]

## 6. Phase I analysis plan (black-box only)

- [ ] Normalize texts, compute WER by accent **and by speaker**, with uncertainty
- [ ] Error-type breakdown (substitution / deletion / insertion), disfluency handling
- [ ] Per-clip disagreement between the two models
- [ ] Whisper insertions / hallucinations
- [ ] Confidence vs. correctness, per accent (output-level scores only)
- [ ] Input-side properties: duration, speech rate, audio quality, gender, L1, word rarity
- [ ] Explain *why* error-heavy groups differ, e.g. sub-groups and what distinguishes them

## 7. Phase II: what did the models learn?

The pairs switched roles after Phase I. Pair A (human-only) analysed the models' internals; Pair B (AI-aided) studied how the models change when fine-tuned on accented speech.

### 7.1 Human-only pair: inside the models

**Notebook:** `phase2_human_pair_revised.ipynb` (input: `edacc_asr_results.csv` and `edacc_acoustic_features.csv` from Phase I)

**Groups (per model, from Phase I):**
- `high_conf_error`: confidence z-score > 0.5 and WER ≥ 0.5
- `low_wer_accurate`: WER ≤ 0.1

**Matching.** Each clip from the smaller group is paired with the most similar clip from the other group: closest duration, same accent preferred, at most 5 clips per speaker. This gives 28 pairs for wav2vec 2.0 and 14 pairs for Whisper-small. Only 14 Whisper clips in the whole sample meet the high-confidence-error definition.

| Technique | Internal information | How it is extracted |
|---|---|---|
| A. k-NN probe per layer | Hidden states of all 13 layers (wav2vec 2.0) and all encoder layers (Whisper) | Mean-pooled over real frames; leave-one-out k-NN (k = 5, cosine distance) predicting error group and accent; permutation test with 2,000 shuffles |
| B. Attention spread | Whisper encoder self-attention | Normalized entropy over real (non-padded) frames; 1 = uniform |
| C. Input saliency | Gradient of Whisper's log-probability of its own transcript (teacher forcing) with respect to the log-mel input | Saliency concentration on real audio relative to a uniform spread |

**Statistics:** Mann-Whitney U, paired Wilcoxon on matched pairs, and an OLS model adjusted for log duration.

**Key results**

| Finding | Evidence |
|---|---|
| wav2vec 2.0 represents its own errors, increasingly with depth | k-NN accuracy 0.86 at layer 10 (chance 0.50, permutation p = 0.0005) |
| wav2vec 2.0 discards accent as it goes deeper | Accent accuracy 0.41–0.45 in early layers → 0.09 at layer 12 (majority baseline 0.29) |
| Whisper's encoder does not separate its errors, but keeps accent in every layer | Best accuracy 0.61, permutation p = 0.86; accent accuracy 0.36–0.57 |
| Whisper's attention is more spread out on its errors | Normalized entropy 0.70 vs 0.68; paired p = 0.017, duration-adjusted p = 0.008 |
| Saliency concentration does not differ between groups | Duration-adjusted p = 0.69 |
| The two techniques agree clip by clip | Spearman +0.53 (p = 0.004) between attention spread and saliency concentration |

### 7.2 AI-aided pair: fine-tuning on accented speech

**Notebook:** `Accent_ASR_Research_Agent.ipynb`

**Setup**
- **Data:** EdAcc validation split, with `IGNORE_TIME_SEGMENT_IN_SCORING` clips, annotation tags (`<LAUGH>`, `<DTMF>`, …) and empty transcripts removed.
- **Accents:** Southern British, Mainstream US, Irish, Italian, Vietnamese.
- **Split:** speaker-disjoint, with no overlap verified by assertions. Training uses 390 clips from 26 speakers (386 after cleaning); evaluation uses 100 clips from 5 held-out speakers, one per accent, 20 clips each.
- **Models:** `facebook/wav2vec2-base-960h` and `openai/whisper-tiny`, fine-tuned for 3 epochs at learning rate 1e-5; the wav2vec feature encoder is frozen.

**Key results (corpus WER on the 100 evaluation clips)**

| Accent | wav2vec 2.0 baseline | wav2vec 2.0 fine-tuned | Whisper-tiny baseline |
|---|---:|---:|---:|
| Italian | 46.7% | 45.3% | 32.9% |
| Southern British English | 50.1% | 48.7% | 42.5% |
| Mainstream US English | 57.5% | 55.1% | 39.8% |
| Irish English | 72.1% | 68.7% | 53.8% |
| Vietnamese | 76.0% | 77.1% | 58.2% |
| **Overall** | **61.5%** | **60.4%** | **46.2%** |

Overall baselines use the same text cleaning as the fine-tuned model. The per-accent baselines use the earlier normalization, so per-accent differences are indicative.

- Whisper-tiny has lower WER than wav2vec 2.0 on every accent.
- Fine-tuning improves wav2vec 2.0 by 1.1 points overall.
- Whisper fine-tuning produced invalid outputs (repetition loops) and is excluded from the comparison. The cause is in the label setup: Whisper's padding token is the same as its end-of-text token (50257), so masking padding hid the stop signal.

### 7.3 Findings that connect both pairs

- **Most Whisper "errors" are style choices, not mishearings.** Of Whisper-small's 14 high-confidence errors, 7 are tidy-ups of conversational speech ("YES YES YES" → "Yes"), 2 are number formatting ("F C THREE TWO P TWO" → "FC32P2"), 2 are repetition loops and 3 are real mishearings. This explains why Whisper's encoder shows no error separation, and why Whisper deletes more than it substitutes (deletion rate 0.44 vs substitution rate 0.10). wav2vec 2.0's errors are mostly misrecognized words (substitution rate 0.40).
- **Repetition loops are Whisper's characteristic failure.** They appear on Jamaican English in Phase I, among the Phase II Whisper errors, and in 14 of 100 fine-tuned Whisper-tiny outputs.

### 7.4 Caveats

- Groups are small (14–28 pairs) and come from few speakers. A rule using speaker identity alone predicts the error group with about 0.55 accuracy, below the probe's 0.86, but the probe does not hold out whole speakers.
- The duration-only and accent-only k-NN baselines are artificially low on matched pairs. Chance and the permutation test are the valid comparisons.
- The fine-tuning evaluation uses one speaker per accent and differs from Phase I in split, Whisper size and accents.

AI use and its effects are documented in `ai_interactions_phase2.md` and `ai_reflection_phase2.md`.

## 8. Setup

```bash
pip install -q "transformers>=4.44" datasets jiwer wordfreq librosa soundfile accelerate
pip install -q scikit-learn scipy statsmodels umap-learn plotly   # Phase I views and Phase II analysis
```

Key libraries: `transformers`, `datasets`, `torch`, `librosa`, `soundfile`, `jiwer`,
`wordfreq`, `pandas`, `seaborn`, `matplotlib`, `scikit-learn`, `scipy`, `statsmodels`.

**Runtime notes**
- Phase I inference: about 4 hours on CPU for 1,422 clips.
- Phase II human-only analysis runs on CPU. It decodes only the 79 matched clips; set `SMOKE_TEST = True` to test with 4 pairs.
- Fine-tuning (AI-aided pair) needs a GPU runtime (`fp16=True`).

## 9. Team

| Pair | Members | Phase I role | Phase II role |
|---|---|---|---|
| A | Sheikh Farzah, Justice Ezirim Ndubuisi | AI-aided | Human-only |
| B | Ebba Wakgari Tilahun, Maria Roychan | Human-only | AI-aided |
