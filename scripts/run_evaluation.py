
"""Run the 25-question CampusSage AI evaluation locally."""

import csv
import json
import re
import time
from pathlib import Path

import psutil

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag_pipeline import CampusSageRAG

ROOT = Path(__file__).resolve().parents[1]
DOCUMENT_PATH = ROOT / "data" / "processed" / "dbatu_ai_ds_syllabus.json"
TEST_PATH = ROOT / "data" / "evaluation" / "qa_test_set.csv"
RESULT_PATH = ROOT / "data" / "evaluation" / "evaluation_results.csv"
SUMMARY_PATH = ROOT / "data" / "evaluation" / "evaluation_summary.json"


def normalize(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def is_abstention(answer):
    """Identify an explicit refusal to answer unsupported questions."""
    text = answer.lower()

    phrases = (
        "couldn't find",
        "could not find",
        "not found in the uploaded document",
        "not stated in the uploaded document",
        "not available in the document",
        "insufficient information",
        "insufficient evidence",
        "cannot be determined",
        "does not contain",
        "not mentioned in the document",
    )

    return any(phrase in text for phrase in phrases)


def keyword_coverage(answer, expected):
    keywords = [
        normalize(item)
        for item in expected.split(";")
        if normalize(item)
    ]

    if not keywords:
        return 0.0

    normalized_answer = normalize(answer)
    matched = sum(
        1 for keyword in keywords
        if keyword in normalized_answer
    )

    return matched / len(keywords)


def main():
    if not DOCUMENT_PATH.exists():
        raise FileNotFoundError(
            f"Processed document not found: {DOCUMENT_PATH}"
        )

    if not TEST_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {TEST_PATH}"
        )

    with open(DOCUMENT_PATH, encoding="utf-8") as file:
        document = json.load(file)

    pages = document["pages"]

    with open(TEST_PATH, newline="", encoding="utf-8-sig") as file:
        questions = list(csv.DictReader(file))

    process = psutil.Process()
    baseline_memory_mb = process.memory_info().rss / (1024 ** 2)
    peak_memory_mb = baseline_memory_mb

    print("\n========================================")
    print(" CAMPUSSAGE AI - QA EVALUATION")
    print("========================================")
    print(f"Questions: {len(questions)}")
    print("Loading local RAG model and document index...")

    rag = CampusSageRAG()
    index_stats = rag.build_index(pages)

    print(f"Index ready: {index_stats['chunks']} chunks")
    print("Starting question evaluation...\n")

    results = []
    total_time = 0.0
    correct_count = 0
    hallucination_count = 0
    answerable_count = 0
    abstained_count = 0

    for position, item in enumerate(questions, start=1):
        question_id = item["question_id"]
        difficulty = item["difficulty"]
        question = item["question"]
        answerable = item["answerable"].strip().lower() == "yes"

        print(f"[{position}/{len(questions)}] {question_id}: {question}")

        start = time.perf_counter()

        try:
            response = rag.answer_question(question)
            answer = response.get("answer", "")
            status = response.get("status", "unknown")
        except Exception as error:
            answer = f"EVALUATION ERROR: {error}"
            status = "error"

        elapsed = time.perf_counter() - start
        total_time += elapsed

        current_memory_mb = process.memory_info().rss / (1024 ** 2)
        peak_memory_mb = max(peak_memory_mb, current_memory_mb)

        abstained = is_abstention(answer)

        if answerable:
            answerable_count += 1

            coverage = keyword_coverage(
                answer,
                item["expected_answer_keywords"],
            )

            expected_pages = [
                page.strip()
                for page in item["expected_pages"].split(";")
                if page.strip()
            ]

            citation_found = all(
                re.search(
                    rf"\[Page\s+{re.escape(page)}\]",
                    answer,
                    re.IGNORECASE,
                )
                for page in expected_pages
            )

            correct = (
                coverage >= 0.50
                and citation_found
                and status != "error"
            )

            hallucinated = False

        else:
            coverage = 0.0
            citation_found = False
            correct = abstained and status != "error"
            hallucinated = not abstained

            if abstained:
                abstained_count += 1

            if hallucinated:
                hallucination_count += 1

        if correct:
            correct_count += 1

        result = {
            "question_id": question_id,
            "difficulty": difficulty,
            "question": question,
            "expected_answer_keywords": item["expected_answer_keywords"],
            "expected_pages": item["expected_pages"],
            "answerable": item["answerable"],
            "actual_answer": answer,
            "response_time_seconds": round(elapsed, 2),
            "correct": correct,
            "hallucinated": hallucinated,
            "keyword_coverage": round(coverage, 2),
            "citation_found": citation_found,
            "status": status,
            "memory_usage_mb": round(current_memory_mb, 2),
        }

        results.append(result)

        # Save after each question so completed results are preserved.
        with open(
            RESULT_PATH,
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=result.keys(),
            )
            writer.writeheader()
            writer.writerows(results)

        print(
            f"   Time: {elapsed:.2f}s | "
            f"Correct: {correct} | "
            f"Coverage: {coverage:.0%} | "
            f"Memory: {current_memory_mb:.1f} MB"
        )

    accuracy = (
        correct_count / len(questions) * 100
        if questions else 0
    )

    average_time = (
        total_time / len(questions)
        if questions else 0
    )

    hallucination_rate = (
        hallucination_count / (len(questions) - answerable_count) * 100
        if len(questions) > answerable_count else 0
    )

    summary = {
        "total_questions": len(questions),
        "correct_answers": correct_count,
        "accuracy_percent": round(accuracy, 2),
        "average_response_time_seconds": round(average_time, 2),
        "total_response_time_seconds": round(total_time, 2),
        "baseline_memory_mb": round(baseline_memory_mb, 2),
        "peak_memory_mb": round(peak_memory_mb, 2),
        "memory_increase_mb": round(
            peak_memory_mb - baseline_memory_mb, 2
        ),
        "unanswerable_questions": len(questions) - answerable_count,
        "correct_abstentions": abstained_count,
        "hallucinations_on_unanswerable": hallucination_count,
        "hallucination_rate_percent": round(
            hallucination_rate, 2
        ),
        "evaluation_method": (
            "Heuristic keyword coverage >= 50% plus expected page "
            "citation for answerable questions; explicit abstention "
            "for unanswerable questions. Manual review is still needed."
        ),
        "index_statistics": index_stats,
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n========================================")
    print(" EVALUATION COMPLETE")
    print("========================================")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Average response time: {average_time:.2f} seconds")
    print(f"Peak process memory: {peak_memory_mb:.2f} MB")
    print(f"Hallucination rate: {hallucination_rate:.2f}%")
    print(f"Results: {RESULT_PATH}")
    print(f"Summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
