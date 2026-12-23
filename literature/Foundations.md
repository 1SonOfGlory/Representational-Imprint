# Reading guide · targeted review, not systematic
Start with 09, 05 and 04. For each, record the model, intervention, comparator, testing distribution, evidence for persistence and what could refute our proposed contribution. Also see ../LITERATURE_DECISION.txt.

| PDF | Role in our study | Decision |
|---|---|---|
|09 ProSocialTuning|Prior work already examines relearning after debiasing.|Compare its endpoints with our separation of global shift, old pattern and new disparity. Relearning alone is not novel.|
|05 Expressed vs encoded bias|Distinguishes internal information from output behaviour.|Our first study measures outputs only. Reserve the internal claim for a later intervention study.|
|04 Lipstick on a Pig|A debiasing metric can miss structure in word embeddings.|Use a second diagnostic. Static embeddings differ from autoregressive prediction.|
|01 The Algorithmic Imprint|Ehsan, Singh, Metcalf and Riedl use the palimpsest to discuss social consequences after withdrawal.|Credit the analogy. Our adaptation asks what survives model correction.|
|03 Bias and Fairness survey|Map data, training and inference interventions.|Choose a second intervention that can be compared at matched initial reduction.|
|02 Language (Technology) is Power|Examines what bias studies call harmful.|Specify whose interests the score represents and what it fails to measure.|
|06 Parameter-efficient debiasing|Compare mitigation strategies under limited compute.|Record model compatibility and capability trade-offs before adapting.|
|10 Chained Tuning|Changes during successive adaptation can vary across groups.|Track controls and report disaggregated changes.|
|07 Underspecification|Similar aggregate outcomes can mask different responses to stress.|Use matched controls and held-out prompts.|
|08 Fairness gerrymandering|Aggregate improvement can obscure subgroup effects.|Inspect item-level changes. Avoid underpowered subgroup claims.|
|11 Goodhart variants|Optimisation can weaken a proxy’s value.|Separate development from confirmation. A Cobra Effect claim requires evidence of worsened harm.|
