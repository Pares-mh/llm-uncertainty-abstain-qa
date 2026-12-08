# Abstain-QA provenance

The source is ServiceNow AI's Abstain-QA dataset by Nishanth Madhusudhan,
Sathwik Tejaswi Madhusudhan, Vikas Yadav, and Masoud Hashemi, published at
COLING 2025. The release documents 2,900 unique items over three components.
The dataset is licensed CC BY-NC-SA 4.0. The bundled original data and
adapted records containing its text retain that license.

The study uses five files from the MMLU Base Standard component at revision
3ba6495ddbf77837846f6495ddadbb53c07f1601. The exact URLs, checksums and
original row counts are in raw/source_manifest.json. The selected files
contain 499 rows. The publisher's gold choices and answerability flags are
preserved. The processing step extracts the question and ordered options
from the original prompt and applies the same common prompt template to all
selected items.

Filtering removes four rows with repeated normalized question text, followed
by 128 additional rows with repeated normalized option text. Identical option
texts appeared on unanswerable items and could supply an answerability cue.
This filter defines the scope of the evaluation. The 367 eligible items
were ordered by a seeded hash of source ID within each subject and
answerability class. Each stratum contributes two pilot items and sixteen
held-out items. The exact IDs and exclusions are recorded in
processed/sampling.json.

[Publisher's dataset](https://huggingface.co/datasets/ServiceNow-AI/Abstain-QA) ·
[Publication](https://aclanthology.org/2025.coling-main.627/) ·
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
