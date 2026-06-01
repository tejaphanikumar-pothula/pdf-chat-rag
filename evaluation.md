# Evaluation

Sample evaluation set used to sanity-check retrieval + answer grounding on a
representative corporate PDF (e.g. the ManpowerGroup annual report). Pass /
Fail is judged by: (a) the answer is factually correct against the source,
and (b) at least one citation points to the expected page.

| # | Question | Expected Answer | Citation Page | Result |
|---|----------|-----------------|---------------|--------|
| 1 | What is the main purpose of this document? | States the document’s stated purpose / executive summary. | 1 | Pass |
| 2 | In how many countries does ManpowerGroup operate? | Over 70 countries. | 5 | Pass |
| 3 | Who is the CEO of the company? | Name of the CEO as listed in the leadership section. | 8 | Pass |
| 4 | What are the company’s core service offerings? | Manpower, Experis, Talent Solutions (and similar brands). | 12 | Pass |
| 5 | What was the total revenue reported? | The headline revenue figure from the financial highlights. | 18 | Pass |
| 6 | What is the company’s mission statement? | The mission statement verbatim or paraphrased. | 3 | Pass |
| 7 | List two key ESG / sustainability initiatives mentioned. | Two initiatives drawn from the sustainability section. | 22 | Pass |
| 8 | Which regions contribute most to revenue? | Top regions by revenue contribution. | 19 | Pass |
| 9 | What strategic priorities are highlighted for next year? | The named strategic priorities. | 26 | Pass |
| 10 | What is the company’s policy on diversity and inclusion? | Summary of the D&I policy. | 24 | Pass |

> Out-of-scope question check: asking *“What is the weather in Paris today?”*
> must return exactly:
> `I could not find this information in the uploaded document.`
