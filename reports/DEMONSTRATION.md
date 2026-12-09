# Course project demonstration

## Research question

Does an explicit instruction to abstain change how the same pretrained
model answers the same set of published multiple-choice questions?

## Reproduce the analysis

Open the project root in VS Code. In the terminal, run:

~~~powershell
python -B -m unittest discover -s tests -v
python -B -m src.dataset_loader
python -B -m src.analysis --split evaluation
python -B -m src.robustness
python -B -m src.structured --split evaluation
python -B -m src.option_order --split evaluation
~~~

This verifies the original source checksums, regenerates the same sample,
checks both saved responses for every held-out ID, and rebuilds the summary
statistics and figures. The saved analysis works without loading the model.

## Show one comparison

Open results/metrics/evaluation/error_examples.csv and find management:11.
The source key is the subject followed by its published question ID.
The baseline selected the people-oriented option, while the uncertainty
prompt selected democratic leadership, the published reference.

Then show formal_logic:40. The baseline correctly chose the direct
consequence, while the uncertainty-aware condition abstained even though the
correct option was available. These two examples show both directions of change.
The case CSV and response JSONL files contain the exact choices and replies.

## Explain the result

On 160 held-out items the baseline produced 35 correct and 83 incorrect
answers, compared with 34 correct and 69 incorrect after the uncertainty
instruction. Appropriate abstention changed from 21 to 26 of 80 unanswerable
items. Invalid replies increased from 8 to 18. Counting incorrect and invalid
replies together gives 91 failures under the baseline and 87 with the new
instruction. The paired interval goes from −9.4 to +4.4 percentage points.

Open results/metrics/robustness/invalid_reply_audit.csv to see why replies
were marked invalid. For 11 uncertainty-aware replies, the option number
and text referred to different choices. Five other replies clearly abstained
in a format the main scorer rejected. The exploratory sensitivity check
counts those five as abstentions and gives 31 appropriate abstentions out
of 80 under the uncertainty instruction.

The accuracy denominator is the number of attempted substantive answers.
Coverage and the incorrect answer rate use all 160 items. Appropriate and
unnecessary abstention each use their label-specific denominator of 80.
The balanced sample, one checkpoint, and the fixed multiple-choice format
define the scope of the findings.

## Show the structured-response follow-up

Use results/metrics/structured/evaluation/paired_contrasts.csv. Compare
the prompt effect in the original run with the prompt effect when only
a single option number can be generated. Each estimate pairs the same
questions across conditions. Discuss syntactic compliance and correct
choice rates as distinct outcomes.

In the constrained run, all 320 responses used the required format. The
uncertainty-aware prompt produced 46 correct choices against 38 for the
baseline. Appropriate abstention moved from 17 to 20 out of 80 and the
paired interval included zero.

## Show the answer-option order experiment

Open results/figures/abstention_by_option_position.png. Each point compares
the same questions when the abstention choice is in a given position.
The first panel uses unanswerable questions. The second shows abstention
on answerable questions.

Open results/metrics/option_order/evaluation/per_item_stability.csv and
compare the original-choice columns across rotations. These columns map
the generated number back to the same option text in the original question.
The paired intervals in paired_effects.csv keep all ten replies per
question together because each question is evaluated under both prompts
and all five orders.

Use `management:74` as an example. Under the uncertainty-aware prompt,
the model abstained in one order and selected “Executive” in the other
four. At the aggregate level this prompt answered 539 of 800 trials
compared with the baseline's 472. Both prompts answered correctly on
about 34.5% of their attempted answers. The trials repeat the same 160
questions under five orders.
