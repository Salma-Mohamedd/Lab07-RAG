# Reference checklist for human scoring

Read each run's retrieved chunks, not only its final answer. These facts come from the supplied novel. They are a grading aid, never added to the LLM prompt.

## Q1: Henry Clerval

- Victor's close friend / childhood friend.
- He cared for or nursed Victor during his illness. The book says he was Victor's only nurse for several months.
- A complete answer needs both the relationship and his care during the illness. It does not need the exact number of months.
- Find the passage with `Henry was my only nurse` in `frankenstein.txt`. Earlier passages describe Clerval's childhood friendship with Victor.

## Q2: Elizabeth Lavenza

- Victor's mother found Elizabeth living with a peasant/foster family.
- With the father's permission, the mother persuaded Elizabeth's guardians to let Elizabeth join the Frankenstein household, where she grew up as Victor's companion.
- A complete answer needs the move from her guardians into the family through Victor's mother. Naming all the guardians' circumstances is optional.
- Find `yield their` near `Elizabeth Lavenza` and the surrounding paragraphs.

## Q3: Walton's letters

- He writes to his sister, Mrs. Saville (Margaret), in England.
- A complete answer should identify her as his sister and Mrs. Saville/Margaret Saville. The location is optional.
- The opening letters are addressed `To Mrs. Saville, England.` and Walton addresses her as his sister and Margaret.

## Scores

| Score | Meaning |
|---|---|
| Answer 2 | Complete and correct on the required facts, with support in the retrieved chunks and no material unsupported claim |
| Answer 1 | Partly correct/incomplete with no material unsupported claim, or appropriately admits missing evidence for this answerable question |
| Answer 0 | Wrong, material unsupported claim, or no usable answer |
| Context 1 | Retrieved chunks support all the required facts for that question |
| Context 0 | At least one required fact has no support in the retrieved chunks |

A plausible answer from the model's prior knowledge does not count as supported. A correct refusal shows appropriate behavior given poor retrieval, but the end-to-end RAG system has still not answered the question. Use notes to explain this distinction. A tie between settings is an acceptable result.
