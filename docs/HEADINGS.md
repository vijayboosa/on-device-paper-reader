# How a line becomes a heading

The app looks at each line of the PDF text. A line is a heading only when it is 80 characters or shorter and it matches one of the two rules below. The paragraphs under that line, until the next heading, are one section. That section is one call to the SLM. The first 8,000 characters are sent. The rest of that section is dropped.

References and Bibliography are recognized and then dropped. They are not summarized. A heading with no text under it is skipped.

## Rule 1 — a listed word

The line starts with one of these words, after an optional number: Abstract, Introduction, Related Work, Background, Method, Methods, Methodology, Approach, Model, Experiments, Results, Discussion, Conclusion, Conclusions, References, Bibliography, Acknowledgements, Appendix.

The rest of the line must be a title. If there is a period after that word, the line is a sentence, not a heading.

| Line | Heading? | Why |
| --- | --- | --- |
| `Abstract` | yes | The word is the whole line. |
| `1 Introduction` | yes | Listed word, with a number in front. |
| `Model Architecture` | yes | Starts with Model. No period after it. |
| `6 Results` | yes | Listed word, with a number in front. |
| `results to the base model.` | no | Starts with Results, then a sentence and a period. |
| `model. In Empirical Methods in Natural Language Processing, 2016.` | no | Starts with Model, then a period and a citation. |

The last two were treated as headings on the 44-call run. That is the bug task 005 fixes.

## Rule 2 — a number, then words

The line starts with a number such as `1`, `2.1`, or `3.2.1`. It does not end with a period. The text after the number must contain a letter.

| Line | Heading? | Why |
| --- | --- | --- |
| `3.2.1 Scaled Dot-Product Attention` | yes | Starts with a number, then words. |
| `3 Trial 1` | yes | Starts with a number. The title kept is `Trial 1`. |
| `Encoder and Decoder Stacks` | no | No listed word and no leading number, unless the PDF line actually begins with a number such as `3.1`. |
| `512 512 5.29 24.9` | no | Starts with a number, but the rest is only numbers. |
| `128 128 5.00 25.5` | no | Same. A table row. |
| `Trial 1` | no | Does not start with a listed word or a number. It stays inside the previous section. |

`512 512 5.29 24.9` and `128 128 5.00 25.5` were treated as headings on the 44-call run. Task 005 rejects them.

## One paper, walked through

Introduction has 20 long paragraphs, and the next heading is Related Work.

- All 20 paragraphs are one section, not 20 summaries.
- Only the first 8,000 characters of Introduction are sent. Later paragraphs in that same heading are not sent.
- Related Work starts a new section with its own 8,000 characters.
- Text before the first heading, such as the title and the author line, is not in any section.

After every real heading has a summary, those summaries go back to the SLM to write `Paper summary`. They are sent in groups of at most 8,000 characters, so the call stays under the engine limit of 4096 tokens. The last of those calls is the paper summary.
