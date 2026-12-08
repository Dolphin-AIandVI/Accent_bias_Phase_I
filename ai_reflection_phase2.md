# AI Reflection and Comparative Analysis: Phase II (Final)

**AI-aided pair (Phase II):** [Ebba Wakgari Tilahun, K52207605] · [Maria Roychan, K12440895]
**Human-only pair (Phase II):** [Sheikh Farzah, K12557094] · [Justice Ezirim Ndubuisi, K12341139]

**Project:** Accent bias in wav2vec 2.0 and Whisper on the EdAcc dataset

This reflection compares the Phase II work of our two pairs. After Phase I the pairs switched roles: Pair B used Generative AI actively and Pair A worked without it. The comparison is based on the notebooks, the saved output files and our experience of the work. Limitations of both pairs are collected in section 9. Section 12 looks across both phases.

---

## 1. What each pair did

|                       | Human-only pair                                                           | AI-aided pair                                              |
|-----------------------|---------------------------------------------------------------------------|------------------------------------------------------------|
| Main question         | Do high-confidence errors look different inside the models, and in which layers? | Can training on accented speech reduce errors, and how do the two models compare on unseen speakers? |
| Models                | wav2vec2-base-960h, Whisper-small                                         | wav2vec2-base-960h, Whisper-tiny                           |
| Data                  | Phase I test-split predictions; matched pairs of error and accurate clips | Validation split; 390 training clips from 26 speakers, 100 evaluation clips from 5 held-out speakers |
| Accents               | All 8 Phase I accents                                                     | Southern British, US, Irish, Italian, Vietnamese           |
| Sample                | 28 pairs (wav2vec), 14 pairs (Whisper), matched on duration and accent    | 20 clips per accent, speaker-disjoint from training        |
| Model information used | Hidden states of every layer, encoder attention, input gradients         | Model weights updated by fine-tuning; model outputs before and after |
| Techniques            | (1) k-NN probe per layer; (2) attention spread; (3) gradient saliency     | Fine-tuning of both models; WER before and after           |
| Controls              | Duration matching, permutation test, paired and duration-adjusted tests   | Speaker-disjoint split, leakage check, identical text cleaning for all WERs |
| Outputs               | Seven figures with statistics in the titles, CSV files of all metrics     | Evaluation CSV files, saved models, an automated research report |

## 2. Record of AI use (AI-aided pair)

The AI-aided pair used GenAI throughout the pipeline: dataset exploration, split design, inference, fine-tuning, debugging and report generation. `ai_interactions_phase2.md` reconstructs the prompts and records what was accepted, modified or rejected.

- Tool and model used: [tool, model version]

## 3. Where the results agree and differ

**Agreement**
- **Whisper is the stronger recognizer, wav2vec 2.0 the more fragile one.** The AI-aided pair found Whisper-tiny ahead of wav2vec on all five accents (46.2% vs 61.5% WER). The human-only pair found that wav2vec's errors are mostly misrecognized words (substitution rate 0.40) whose difficulty is visible in its representations.
- **Repetition loops are Whisper's characteristic failure.** They appear in the fine-tuned Whisper outputs of the AI-aided pair and among the human-only pair's Whisper errors, and match the loops found on Jamaican English in Phase I.

**Differences**

| Aspect | Human-only | AI-aided |
|---|---|---|
| Angle | Inside the models: what distinguishes errors in the representation space | Behaviour under adaptation: what training on accented speech changes |
| Main contribution | Layer-wise picture of where errors and accent are encoded | Clean, speaker-disjoint benchmark and a fine-tuning pipeline for both models |
| Accent | wav2vec removes accent information layer by layer; Whisper keeps it | Vietnamese and Irish are hardest for both models, before and after fine-tuning |

The two directions complement each other: one explains how the models represent errors, the other tests whether extra accented data changes them.

## 4. Insights found by each pair

**Human-only pair**
- **wav2vec 2.0 represents its own errors.** A k-NN probe separates error clips from accurate clips with 86% accuracy at layer 10 (chance 50%, permutation p = 0.0005), and separation grows with depth.
- **wav2vec 2.0 discards accent as it goes deeper.** Accent is recognizable in early layers (0.41–0.45) and falls below the majority baseline by layer 12 (0.09). Whisper's encoder keeps accent in every layer (0.36–0.57).
- **Whisper's encoder does not separate its errors** (best 0.61, permutation p = 0.86), a clear contrast with wav2vec.
- **Attention is more spread out on Whisper's errors** (normalized entropy 0.70 vs 0.68; duration-adjusted p = 0.008), while saliency concentration does not differ. The two techniques agree clip by clip (Spearman +0.53, p = 0.004).
- **The design improved during the work.** The first attention measure was replaced by entropy on real (non-padded) frames, and baselines plus a permutation test were added so the results can be judged against chance.

**AI-aided pair**
- **Clean evaluation data.** It removed `IGNORE_TIME_SEGMENT_IN_SCORING` clips, annotation tags and empty transcripts. These issues were open in Phase I and now have a working solution.
- **A leakage-free evaluation design.** Training and evaluation speakers are disjoint, verified with assertions, so results reflect unseen speakers.
- **A working fine-tuning pipeline for both models**, with checks that every label sequence fits its audio, as CTC requires.
- **Fine-tuning gives wav2vec 2.0 a consistent gain**: 61.47% → 60.36% WER, with every accent improving except Vietnamese.
- **Diagnosis of Whisper fine-tuning.** The pair identified the label format as the source of the problem, rebuilt the labels with the correct English prefix, and correctly kept the invalid result out of the conclusions.
- **Fair comparisons.** The pair noticed that baseline and fine-tuned WER used different text cleaning and recomputed the baseline.

**Found together in the team review**
- **Most Whisper "errors" are style choices, not mishearings.** Of the 14 high-confidence errors, 7 are tidy-ups of conversational speech ("YES YES YES" → "Yes"), 2 are number formatting ("F C THREE TWO P TWO" → "FC32P2"), 2 are loops and 3 are real mishearings. This explains why Whisper's encoder shows no separation, and Phase I's finding that Whisper deletes more than it substitutes.
- **The cause of the Whisper fine-tuning loops.** Whisper's padding token is the same as its end-of-text token (50257), so masking padding also hid the stop signal during training.
- **A robustness check for the main result.** Speaker identity alone predicts the error group with only about 0.55 accuracy, so it does not explain the wav2vec probe's 0.86.

## 5. Visualization choices

**Human-only pair.**
- Each question has its own view. The layer-wise probe plot puts chance, a permutation threshold and simple baselines on the same axes, so the result can be read at a glance.
- PCA plots are shown twice, coloured by error group and by accent, which makes the "errors yes, accent no" contrast visible for wav2vec.
- Boxplots show every clip and report three tests in the title.
- A scatter plot compares attention and saliency directly, as the brief asks for when two techniques are used.

**AI-aided pair.**
- Results are reported as tables per accent and per model, which suits a before/after comparison of fine-tuning and makes the numbers easy to reuse.
- The research report collects setup, results and limitations in one document, generated from the project files.
- The evaluation CSV files keep every prediction next to its reference, which made the team review in section 4 possible.

## 6. Breadth and depth of investigation

- **AI-aided pair: breadth.** With AI support, the pair covered a full pipeline in one phase: a new speaker-disjoint split, text cleaning, fine-tuning of two different architectures, evaluation, and an automated report. That is more engineering than either pair attempted in Phase I.
- **Human-only pair: depth.** The pair asked a narrow question and answered it thoroughly: every layer of both models, three techniques and statistical controls.
- **The pattern reversed from Phase I**, where the AI-aided pair had more breadth of analysis and the human-only pair more interpretation. In Phase II, AI support again brought breadth, this time in engineering.
- **Practices carried over.** The human-only pair was the AI-aided pair in Phase I. Practices first suggested by AI in Phase I (speaker awareness, duration as a confound) appear in their Phase II work without AI. [Pair A to confirm.]

## 7. Confidence and the evidence behind it

- **Human-only pair: [state the pair's felt confidence].** The wav2vec result rests on a permutation test (p = 0.0005) and survives a speaker-identity check. The Whisper attention result holds after adjusting for duration (p = 0.008).
- **AI-aided pair: [state the pair's felt confidence].** The wav2vec fine-tuning result is reproducible from the saved evaluation file (60.36%) and rests on a speaker-disjoint design. The pair's report states its limitations explicitly, which reflects well-calibrated confidence.
- **What the evidence supports.** Both pairs support descriptive conclusions about the clips and speakers studied. Section 9 lists what limits generalization.

## 8. Did AI assistance save time or add verification work?

- **Time saved.** AI let the AI-aided pair move quickly through unfamiliar technical steps: the new audio decoding API, CTC label formats, Trainer configuration and speaker-disjoint splitting. A pipeline that fine-tunes two architectures was built within one phase.
- **Verification work.** Every step was checked with assertions: split sizes, speaker overlap, sampling rates, empty labels and CTC lengths. Whisper fine-tuning needed several rounds of debugging, which led to correct identification of the label format problem.
- **Team-level review with GenAI (Claude).** After both pairs finished, the team used Claude to read both notebooks and the saved outputs:
  - recompute WER from the CSV files;
  - read the Whisper error clips and outputs;
  - check speaker overlap and baselines;
  - draft this reflection and the interaction record, revised at the team's direction.
  The joint findings in section 4 come from this review, with every number recomputed from the saved files.
- **Net effect.** AI made a large engineering scope possible in limited time. Combining it with a careful human-only analysis and a joint review gave the team both breadth and depth.

## 9. Limitations

**AI-aided pair**
- **Phase II focus.** The work concentrates on fine-tuning and does not analyse internals (representations, attention or gradients), so it does not provide the two explanation techniques the brief asks for. The human-only pair's analysis covers this part for the group.
- **Continuity with Phase I.** The change to the validation split, Whisper-tiny and five accents means results cannot be compared directly with Phase I. Nigerian and Jamaican English, the hardest accents in Phase I, are not included.
- **Traceability.** Most result cells have no saved output, and report numbers were entered by hand. The wav2vec result (60.36%) is reproducible from the saved file, but the reported Whisper fine-tuning figure (535.56%) does not match the saved file (148.0%). The corrected Whisper run was not evaluated.
- **Small evaluation.** One speaker per accent and 20 clips per accent.
- **Hidden failure modes.** A single WER per model hid that 14 looping clips caused 74% of fine-tuned Whisper's errors, and that fine-tuned wav2vec returned nothing on 15 short clips.
- **Terminology.** The "autonomous research agent" checks files and writes a report; "automated reporting script" describes it more accurately.

**Human-only pair**
- **Small groups.** Only 14 Whisper clips in all 1,395 meet the high-confidence-error definition, which limits the Whisper tests.
- **Baselines distorted by matching.** Because each clip's nearest neighbour in duration or accent is its matched partner, the duration-only and accent-only baselines are artificially low (Whisper duration-only = 0.00). Chance and the permutation test are the valid comparisons.
- **Attention framing.** The raw attention peak is labelled a failed design, but it still separates the groups after adjusting for duration. "Replaced by a better-defined measure" is more accurate.
- **No speaker-held-out probe**, and no closing written conclusions in the notebook.

**Failure patterns observed in AI-assisted work** (required by the brief)
1. **Scope drift towards performance.** The AI turned "what did the model learn?" into "can fine-tuning lower WER?".
2. **A single number can hide the failure.** Aggregate WER hid the looping clips.
3. **Patching before diagnosing.** Several fixes were tried before looking at the model's outputs.
4. **Plausible code with silent issues.** Examples: `fp16=True` on a CPU runtime, digits deleted during cleaning, padding masked together with end-of-text.

## 10. Emerging best practices for using AI in this work

1. **Restate the course question in every prompt** ("Phase II: open the box; at least two explanation techniques").
2. **Look at 10 raw outputs before trusting any aggregate number.**
3. **Ask for the root cause before asking for a fix**: "show me the predictions and the labels first".
4. **Read every reported number from a saved file**, and keep each cell's output.
5. **Ask the AI which simple explanation could produce a result** (clip length, speaker identity, matching artefacts).
6. **Keep the Phase I data, models and groups** unless there is a stated reason to change them.
7. **Save the prompt log from the first prompt.**
8. **Use AI where it is strongest**: data cleaning, leakage checks, unfamiliar APIs and pipeline code all went quickly and correctly.

## 11. Summary

1. The pairs took complementary directions. The human-only pair studied what the models represent; the AI-aided pair studied how the models respond to training on accented speech.
2. The human-only pair showed that wav2vec 2.0 represents its own errors (86% at layer 10, p = 0.0005) while discarding accent information layer by layer, and that Whisper's attention is more spread out on its errors.
3. The AI-aided pair built a clean, speaker-disjoint benchmark and a fine-tuning pipeline for both models. It showed a consistent improvement for wav2vec 2.0 and identified the label format as the source of Whisper's fine-tuning problem.
4. The joint review connected the two: most Whisper "errors" are style choices rather than mishearings, and repetition loops link both pairs' results with Phase I.
5. Across both phases, AI added speed and breadth, and human judgement directed the question and checked the results.

## 12. Across both phases

| | Phase I | Phase II |
|---|---|---|
| AI-aided pair's contribution | Breadth of analyses and evidence (8 accents, speaker-level views) | Data cleaning, speaker-disjoint evaluation, fine-tuning of two architectures |
| Human-only pair's contribution | Clear written interpretation and a training-data hypothesis | Controlled, layer-wise analysis of model internals |
| Where human judgement mattered most | Normalization, sampling, speaker variation | Choosing the question, reading raw outputs, checking numbers against files |

In both phases AI made a larger scope possible: more analyses in Phase I, more engineering in Phase II. The human-only work supplied the interpretation that turned results into findings. The same pair produced the broad Phase I work with AI and the focused Phase II work without it, which suggests the difference comes from how AI shapes the process rather than from who did the work.
