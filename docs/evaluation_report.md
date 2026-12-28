# CampusSage AI – Evaluation Report

## 1. Evaluation Dataset

A total of 25 questions were tested against the 79-page academic syllabus.

| Difficulty | Number of questions |
|---|---:|
| Easy | 10 |
| Hard | 10 |
| Unanswerable | 5 |
| **Total** | **25** |

## 2. Baseline Results

| Metric | Result |
|---|---:|
| Average response time | 18.58 seconds |
| Total response time | 464.49 seconds |
| Baseline process memory | 411.73 MB |
| Peak process memory | 550.73 MB |
| Searchable chunks | 220 |
| Strict automated accuracy | 0% |
| Automated unanswerable hallucination flags | 5/5 |

## 3. Observations

Testing identified the following issues:

1. Some questions retrieved unrelated syllabus pages.
2. Some generated answers included information not supported by the retrieved passages.
3. Page citations were missing in several responses.
4. The abstention detector incorrectly classified some valid refusals as hallucinations.
5. The small local model sometimes generated repetitive or incomplete answers.

## 4. Worst Failure Cases

- **E03:** Retrieved unrelated engineering mathematics content instead of relevant cloud computing information.
- **H09:** Misinterpreted DDP and retrieved unrelated syllabus content.
- **U01:** Generated unsupported placement information.
- **U03:** Misinterpreted a syllabus matching condition as a guaranteed pass percentage.

## 5. Proposed Improvements

- Improve topic-aware retrieval and course-specific filtering.
- Improve citation validation.
- Strengthen the abstention detector.
- Reduce irrelevant context passed to the language model.
- Improve the evaluation logic to distinguish incorrect answers from correct refusals.

## 6. Before-and-After Comparison

The recorded measurements represent the baseline configuration. A controlled post-improvement evaluation has not yet been completed, so no improved accuracy or performance figures are claimed.

A second evaluation using the same 25 questions is required to measure the impact of retrieval and abstention improvements.

## 7. Conclusion

The baseline demonstrates that a small local LLM can run on a personal laptop and process academic documents. However, retrieval accuracy, grounding and citation reliability require further improvement before the system can be considered dependable for academic use.