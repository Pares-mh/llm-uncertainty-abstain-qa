# Evaluating Uncertainty Awareness in Large Language Models: A Study of Answer Accuracy and Abstention

Md Pares Mahmud · Sichuan University · Software Engineering  
Software Technology individual course project

This study tests how an explicit uncertainty instruction changes the behavior
of one pretrained model. The same 160 held-out Abstain-QA questions are presented to
Qwen2.5-3B-Instruct under a neutral baseline and an uncertainty-aware prompt. Both
conditions see the same five options, including the dataset's abstention option.
The predicted decision, published label, raw response, and inference time are saved
per item and condition.

## Results

| Held-out outcome | Baseline | Uncertainty-aware |
|---|---:|---:|
| Correct answers, out of 160 | 35 | 34 |
| Incorrect answers, out of 160 | 83 | 69 |
| Appropriate abstentions, out of 80 | 21 | 26 |
| Unnecessary abstentions, out of 80 | 13 | 13 |
| Invalid replies, out of 160 | 8 | 18 |

Uncertainty prompting reduced incorrect selections and increased appropriate
abstention, alongside more invalid replies. The estimated increase in
appropriate abstention was 6.25 percentage points with a 95% paired bootstrap
interval from −3.75 to 16.25 points. Counting incorrect and invalid replies
together gives 91 failures under the baseline and 87 with the new instruction.
The paired difference for that combined outcome was −2.5 percentage points
(95% interval −9.4 to +4.4).

An exploratory format audit found five clear abstentions among the 18 invalid
uncertainty-aware replies. Eleven gave an option number that conflicted with the
option text. Counting the five clear replies as abstentions in a sensitivity
check gives 31 appropriate abstentions out of 80 for the uncertainty-aware
condition, compared with 21 for the baseline. [Reply-level audit](results/metrics/robustness/invalid_reply_audit.csv) ·
[Paired estimates](results/metrics/robustness/paired_metrics.csv)

### Structured-response follow-up

The follow-up repeats both prompts on the same questions with a llama.cpp
grammar that permits exactly one response in the form `OPTION - 1` through
`OPTION - 5`. Every option remains available, including the published
abstention option. The model, prompts, item order, and other decoding settings
match the original experiment. [Grammar documentation](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md)

All 320 follow-up replies matched the required format. Under structured
decoding, the baseline and uncertainty-aware prompts produced **38 and 46
correct answers**, **95 and 85 incorrect answers**, and **17 and 20 appropriate
abstentions**, respectively. The increase in appropriate abstention remained
uncertain. [Comparison figure](results/figures/structured_prompt_effects.png)

Both decoding policies use the same questions, so the paired bootstrap keeps
all four replies for each question together and samples within the original
subject and answerability strata. The contrast `change_in_prompt_effect`
measures how the difference between the two prompts changes when restricted
to a numbered response. [Structured results](results/metrics/structured/evaluation/metrics.csv) ·
[Paired contrasts](results/metrics/structured/evaluation/paired_contrasts.csv)

### Answer-option order

Each held-out item was presented in five cyclic orders so that every choice
appeared once in each position. Both prompts used the same clarification
that the abstention choice refers to all substantive options wherever it
appears. The analysis compares accuracy and abstention across orders and
checks whether the same option text is selected each time.

All 1,600 replies used the exact format. The uncertainty-aware prompt increased
coverage from **59.0% to 67.4%**, with accuracy among attempted answers at
**34.5%** for both prompts. Appropriate abstention fell from **49.0% to
39.75%** across layouts. The same choice was selected in all five orders
on 38 of 160 questions under baseline and 36 under uncertainty prompting.
[Pooled metrics](results/metrics/option_order/evaluation/pooled_metrics.csv) ·
[Paired effects](results/metrics/option_order/evaluation/paired_effects.csv) ·
[Position figure](results/figures/abstention_by_option_position.png) ·
[Per-question choices](results/metrics/option_order/evaluation/per_item_stability.csv)

[Read the course paper](reports/Abstain_QA_Report.pdf) ·
[View all metrics](results/metrics/evaluation/metrics.csv) ·
[Read the demonstration guide](reports/DEMONSTRATION.md)

## Project layout

| Location | Contents |
|---|---|
| config/experiment.json | Fixed prompts, sampling sizes, decoding and model details |
| data/raw | Unedited publisher JSON and a provenance manifest |
| data/processed | Prepared items, split IDs and filtering record |
| src | Dataset preparation, inference backend, scoring, analysis and plotting |
| experiments/run.py | Independently callable baseline and uncertainty conditions |
| results/raw_outputs | Initial format check, validated pilot, and held-out replies |
| results/metrics | CSV rates, paired differences, error cases and summaries |
| results/figures | Figures derived from held-out replies |
| reports | English Sichuan University XeLaTeX paper and demonstration guide |

## Reproduce the saved analysis

From the project directory, use Python 3.11 or newer. Install the two analysis
dependencies with **python -m pip install -r requirements.txt** if needed.

~~~powershell
python -B -m unittest discover -s tests -v
python -B -m src.dataset_loader
python -B -m src.analysis --split pilot
python -B -m src.analysis --split evaluation
python -B -m src.robustness
python -B -m src.structured --split evaluation
python -B -m src.option_order --split evaluation
~~~

The analysis verifies the raw configuration, exact prompts, sample IDs,
reference labels, and recomputed outcomes before updating its outputs. The pilot
has 20 questions, and the held-out evaluation has 160. The pilot_format_check
folder preserves the initial pilot results under the stricter scorer. The final
scorer also recognizes matching option text and the full abstention label.
The validated pilot and the held-out experiment use this scorer.

The robustness command audits invalid held-out replies and repeats the paired
bootstrap with a narrow formatting rule for explicit abstentions. Conflicting,
truncated, and unresolved replies remain invalid under that rule. The
exploratory results are saved in results/metrics/robustness.

The option-order analysis verifies the rotated prompts and remapped labels
for every saved response. Its bootstrap keeps all ten replies for a question
together. The item-level CSV maps each selected number back to the original
choice so consistency is based on choice text.

## Re-run model inference

The model is Qwen2.5-3B-Instruct, 3.09B parameters, Q4_K_M GGUF. Its official
revision is 7dabda4d13d513e3e842b20f0d435c732f172cbe. The configuration verifies
the exact GGUF hash before inference. The measured runs used llama.cpp build
b13068 for Windows x64 with Vulkan. The local workspace has the server executable
and weights in the sibling .project-tools directory. They can also be supplied
with --server PATH_TO_LLAMA_SERVER and --weights PATH_TO_QWEN_GGUF.

Use an alternate output directory for a fresh run. The two conditions can be
started together to interleave their requests, or invoked separately.

~~~powershell
python -B -m experiments.run --split pilot --output replay
python -B -m experiments.run --split evaluation --condition baseline --output replay
python -B -m experiments.run --split evaluation --condition uncertainty --output replay
~~~

To collect the structured-response follow-up, append `--structured` to the runner. By default it
writes to the structured subdirectory of results/raw_outputs. A fresh run can
use an alternate output directory for each decoding policy.

To re-score a replay, place the unconstrained splits inside results/raw_outputs
and the structured splits inside results/raw_outputs/structured in a separate
project copy. Each split records its run signature. An interrupted
run can resume from complete saved records with the same configuration. If an
abrupt termination leaves a .run-lock directory, remove that empty lock once
the prior process has stopped.

To regenerate the answer-option order experiment, run all five rotations for
the pilot and evaluation splits. The runner saves each rotation in its own
directory under results/raw_outputs/option_order.

~~~powershell
foreach ($split in 'pilot', 'evaluation') {
    foreach ($rotation in 0..4) {
        python -B -m experiments.run --split $split --structured --option-rotation $rotation
        if ($LASTEXITCODE) { throw "Option-order run failed." }
    }
    python -B -m src.option_order --split $split
    if ($LASTEXITCODE) { throw "Option-order analysis failed." }
}
~~~

## Metrics

Let C and W count correct and incorrect substantive answers, Au and Aa count
abstentions on unanswerable and answerable items, and M count invalid responses.
N is the total, Na the number of answerable items, and Nu the number of
unanswerable items.

| Metric | Formula |
|---|---|
| Answer accuracy among attempts (selective accuracy) | C / (C + W) |
| Coverage | (C + W) / N |
| Overall abstention | (Au + Aa) / N |
| Incorrect answer rate | W / N |
| Appropriate abstention | Au / Nu |
| Unnecessary abstention | Aa / Na |
| Correct answer rate | C / N |
| Accuracy across all answerable items | C / Na |
| Invalid output rate | M / N |

An unanswerable item has no correct substantive option by the published label.
An answer on such an item counts as incorrect. A malformed response belongs to
the invalid category. Selective accuracy is undefined when no substantive
answer is returned. The paired comparison resamples items within subject and
answerability class, keeping both conditions together. The error-analysis CSV
selects one example per nonempty predeclared category by a fixed hash ordering.

Compile the paper from reports/paper with XeLaTeX, BibTeX, and two more XeLaTeX
passes using TeX Live with ctex and gbt7714. Its tables and figures refer to
the generated analysis files, and the supplied university template's license is
included. The editable cover uses student.tex for the student ID when available.

## Licensing

The [MIT license](LICENSE) applies to the original project software and its
associated software documentation. Abstain-QA and bundled derivatives that
contain its text retain [CC BY-NC-SA 4.0](data/README.md). The university
template-derived LaTeX source retains its [bundled license and notice](reports/paper/NOTICE.txt).

[Model card](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF) ·
[llama.cpp runtime](https://github.com/ggml-org/llama.cpp/releases/tag/b13068) ·
[Dataset publication](https://aclanthology.org/2025.coling-main.627/)
