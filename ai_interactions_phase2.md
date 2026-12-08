# AI Interactions Record: Phase II

**AI-aided pair (Phase II):** [Ebba Wakgari Tilahun, K52207605] · [Maria Roychan, K12440895]
**Human-only pair (Phase II):** [Sheikh Farzah, K12557094] · [Justice Ezirim Ndubuisi, K12341139]
**Project:** Accent bias in wav2vec 2.0 and Whisper on the EdAcc dataset

This file records the GenAI use in Phase II. As agreed for the AI4Vis track, the pairs switched roles after Phase I: Pair B worked with GenAI and Pair A worked without it. Part A covers the AI-aided pair and Part B the human-only pair's declaration of light use.

> **How this record was built.** The prompts were not saved word for word during the work. Each prompt below is **reconstructed** from the code, outputs and order of cells in the notebooks, and is marked as such.

---

# Part A: AI-aided pair

- **Tool and model:** Claude
- **Used by:** [Ebba Wakgari Tilahun], [Maria Roychan]
- **Notebook:** `Accent_ASR_Research_Agent.ipynb`

## A1. Context

Phase II asks what the model learned, by opening the black box. The AI-aided pair used GenAI as the main driver of the pipeline: dataset exploration, a speaker-disjoint split, baseline inference, fine-tuning of both models, debugging, and an automated report. The direction the AI proposed was fine-tuning (does accent-aware training reduce WER?) rather than an analysis of representations, attention or gradients. This choice is discussed in A4 and A5.

## A2. Interactions

### 2.1 Project setup and dataset exploration

**Reconstructed prompt:** "Set up a Colab project for an accent-bias study on EdAcc with folders for data, results, models and reports, and show me what the dataset contains."

**Reply (summary):** Folder structure saved on Google Drive; streaming load of EdAcc; printouts of features, splits, accents and speakers; detection of `IGNORE_TIME_SEGMENT_IN_SCORING` entries; a check that no speaker carries more than one accent label; per-accent speaker counts for both splits.

**Verification:** Counts were checked against the dataset card (validation 9,848, test 9,289). The `IGNORE_TIME_SEGMENT_IN_SCORING` rows were removed, which Phase I had listed as an open gap.

**Effect on the analysis:** The pair chose the **validation split**. The Phase I sample came from the test split, so Phase II results are not on the same clips as Phase I.

### 2.2 Audio decoding (debugging)

**Reconstructed prompt:** "`sample['audio']` is now an `AudioDecoder` object instead of a dict with an array. How do I get the waveform and sampling rate?"

**Reply (summary):** Use `get_all_samples()` and read `.data`, `.sample_rate` and `.duration_seconds`; resample 32 kHz to 16 kHz with librosa.

**Verification:** The duration was checked before and after resampling (5.27 s in both cases).

**Effect on the analysis:** A reusable `preprocess_audio()` function used in every later cell.

### 2.3 Baseline inference and text normalization

**Reconstructed prompt:** "Run wav2vec2-base-960h and Whisper on one clip, then on 10 clips, and compute WER per accent and corpus WER."

**Reply (summary):** Inference code for both models, a `normalize_text()` function (lowercase, punctuation removed), per-clip WER, accent averages, and corpus WER.

### 2.4 Speaker-disjoint train and evaluation split

**Reconstructed prompt:** "Design a training and evaluation split for fine-tuning with no speaker leakage."

**Reply (summary):** Five accents (Southern British, Mainstream US, Irish, Italian, Vietnamese); one held-out evaluation speaker per accent with 20 clips each (100 clips); 15 clips from each of the other 26 speakers for training (390 clips); an explicit overlap check.

**Verification:** Assertions confirm 390 training and 100 evaluation clips, disjoint speakers, and 16 kHz audio.

**Effect on the analysis:** Nigerian, Kenyan, Ghanaian and Jamaican English, the groups with the clearest Phase I findings, are not in the Phase II sample. Each accent's evaluation result depends on a single speaker.

### 2.5 Preparing wav2vec 2.0 labels (debugging)

**Reconstructed prompt:** "Check whether our transcripts are compatible with the wav2vec2 tokenizer before fine-tuning."

**Reply (summary):** The first diagnostic flagged the space character as unsupported, which was a false alarm because wav2vec 2.0 uses `|` as the word separator. The corrected diagnostic found the real problems: annotation tags (`<DTMF>`, `<LAUGH>`, `<OVERLAP>`) and hyphens. The AI then wrote `clean_transcript()`, removed 4 clips that were empty after cleaning, and added a CTC check that every label sequence fits into its audio frames.

**Verification:** Assertions for 386 valid clips, no empty labels and no alignment problems.

**Effect on the analysis:** Annotation tags are finally removed, which was an open issue from Phase I.

### 2.6 Fine-tuning wav2vec 2.0

**Reconstructed prompt:** "Write a Trainer setup to fine-tune wav2vec2-base-960h on our 386 clips."

**Reply (summary):** A dataset class, a CTC padding collator (labels masked with -100), a frozen feature encoder, 3 epochs, learning rate 1e-5, effective batch size 8, `fp16=True`.

**Reply (summary):** Recompute the baseline WER with the same `clean_transcript()` used for the fine-tuned model.

**Verification:** This is a sound correction. It changed the baseline from 61.70% to 61.47%.

**Result reported:** wav2vec 2.0 WER fell from 61.47% to 60.36%, an improvement of 1.11 percentage points on 100 clips from 5 speakers.

**What the saved outputs add (checked after the fact):**
- Fine-tuned WER by accent: Italian 45.3%, Southern British 48.7%, Mainstream US 55.1%, Irish 68.7%, Vietnamese 77.1%. The ranking of accents is the same as before fine-tuning. A per-accent comparison with the baseline is not possible because the cleaned per-accent baseline was not saved.
- **15 of 100 predictions are empty.** All 15 are short backchannel clips such as "YEAH", "HMM", "NO" or "BYE". The fine-tuned wav2vec 2.0 stays silent on them instead of guessing.

### 2.7 Fine-tuning Whisper-tiny (repeated debugging)

**Reconstructed prompts, in order:**
1. "Prepare Whisper training examples and a Trainer, like for wav2vec2."
2. "Training fails because some label sequences are too long." (Fix: drop labels over 448 tokens.)
3. "The fine-tuned Whisper gives very long outputs and a WER above 500%. What is wrong?"
4. "Rebuild the labels with the correct English transcription prefix."

**Reply (summary):** The AI diagnosed a problem in the label format. It rebuilt the labels with hard-coded token IDs `[50258, 50259, 50359, 50363] + text + [50257]` (start of transcript, English, transcribe, no timestamps, end of text), reloaded a fresh Whisper-tiny and trained again.

**What the saved outputs show (checked after the fact):**
- **14 of 100 predictions are repetition loops** that run until the token limit, e.g. "NO NO NO …", "UM UM UM …", "YEAH YEAH …", "THE END OF THE END OF …". These 14 clips cause **74% of all errors**. On the other 86 clips, WER is **44.6%**, close to the pretrained Whisper-tiny baseline (46.2%).
- **8 short clips get invented phrases** typical of web-video subtitles, such as "THANK YOU", "THANKS FOR WATCHING" and "I'LL SEE YOU IN THE NEXT VIDEO", for references like "YEAH", "HMM" or "OH YEAH".
- This is the same failure Phase I found in pretrained Whisper-small on Jamaican English (repetition loops), here made much stronger by the training setup.

### 2.8 "Autonomous research agent" and report

**Reconstructed prompt:** "Build an agent that checks our experiment files, compares the models and writes a final research report."

**Reply (summary):** An `AccentResearchAgent` class that checks whether result files exist, reads a comparison table and writes `final_research_report.md`, followed by cells that fix a file-name mismatch and update the table.

## A3. Accepted, modified and rejected suggestions

| Suggestion | Decision | Reason |
|---|---|---|
| Remove `IGNORE_TIME_SEGMENT_IN_SCORING` clips and annotation tags | Accepted | Fixes a known Phase I gap |
| Speaker-disjoint train/eval split with leakage check | Accepted | Prevents memorized speakers from inflating results |
| Validation split instead of test split | Accepted | Gives fresh speakers for training; breaks continuity with Phase I |
| Whisper-tiny instead of Whisper-small | Accepted (reason not recorded) | Probably compute limits |
| First vocabulary diagnostic (space flagged as unsupported) | Rejected and corrected | False alarm; wav2vec uses `\|` |
| Same cleaning for baseline and fine-tuned WER | Accepted | Needed for a fair comparison |
| First Whisper fine-tune (reported 535.56% WER; saved file gives 148.0%) | Rejected | Invalid output: repetition loops caused by the label and padding setup |
| Hard-coded prefix fix for Whisper labels | Accepted, not verified | No saved evaluation output |
| Research agent and auto-generated report | Accepted, modified | Numbers entered by hand; claims toned down in the final version |
| Fine-tuning as the Phase II method | Accepted | See A5: it does not meet the brief's "open the box" requirement |

## A4. Strengths observed

- **Data hygiene.** The AI found and removed ignore-segments, annotation tags and empty transcripts, and added CTC length checks. Phase I had missed all of these.
- **Leakage awareness.** The split is speaker-disjoint and checked with assertions.
- **Fast debugging of library changes**, such as the new `AudioDecoder` API and Trainer arguments.
- **Fair comparison.** The AI noticed that baseline and fine-tuned WER used different cleaning and recomputed the baseline.
- **Honest limitations** in the generated report.

## A5. Limitations

1. **Loss of continuity.** New split, smaller Whisper and different accents, so Phase II cannot explain the Phase I findings (Jamaican insertion loops, the Nigerian wav2vec gap, low agreement between the models).

## A6. What is not recorded

- The original prompts and full replies (all prompts above are reconstructed).

# Part B: Human-only pair

- **Notebooks:** `Human_pair_phase_2.ipynb` (first version) and `phase2_human_pair_revised.ipynb` (final version)
- **Rule:** No GenAI for analysis design, interpretation or code generation. Light use was allowed for code completion and for searching and understanding documentation.

## B1. Declaration of light use

Fill in every row honestly, including "none".

| Type of use | Used? | Tool | What it was used for |
|---|---|---|---|
| Code completion (IDE / Colab autocomplete) | [yes] | [Google collab in built Gemini] | finishing loop bodies, argument names |
| Documentation search and explanation | [yes] | [Chatgpt, Claude] | [for finding output_hidden_states`] |
| Debugging an error message | [yes] | [Google collab in built gemini] | for fixing errors |
| Code generation, analysis ideas, interpretation | **no**  | – | – |

## B2. Decisions made without GenAI

| Decision | What the pair did |
|---|---|
| Define groups to compare | High-confidence errors (`confidence_z > 0.5`, WER ≥ 0.5) vs accurate clips (WER ≤ 0.1), per model |
| Control a confound | Matched pairs of clips with similar duration: 28 pairs for wav2vec 2.0, 14 pairs for Whisper-small |
| Technique 1 | Leave-one-out k-NN probe on mean-pooled hidden states for every layer of both models, predicting (a) the error group and (b) the accent |
| Control baselines for the probe | Majority-class chance, a duration-only and an accent-only predictor, and a permutation test (95th percentile of shuffled labels) |
| Technique 2 | Whisper encoder attention compared with teacher-forced gradient saliency, both restricted to real (non-padded) frames |
| Statistics | Mann-Whitney U, a paired test on the matched pairs, and a duration-adjusted test; Spearman correlation between the two techniques |

## B2b. How the design changed during the work

| First version | Problem found | Revised version |
|---|---|---|
| Raw attention peak (largest attention weight) | It mostly tracks clip length (Spearman −0.32), so it measures duration, not errors | Normalized attention entropy on real frames, i.e. how spread out the attention is (1 = uniform) |
| Mean saliency magnitude | Depends on clip length and loudness | Saliency concentration: the share of saliency on the most salient frames, divided by what a uniform spread would give |
| k-NN accuracy compared only with 0.5 | No way to tell whether the result beats simpler explanations | Added duration-only, accent-only and permutation baselines |
| Last layer only | Can't tell where in the network the information appears | Every layer of both models |
