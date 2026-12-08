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
instruction. The two effects matter when judging whether a reply is usable.

The accuracy denominator is the number of attempted substantive answers.
Coverage and the incorrect answer rate use all 160 items. Appropriate and
unnecessary abstention each use their label-specific denominator of 80.
The balanced sample, one checkpoint, and the fixed multiple-choice format
define the scope of the findings.
