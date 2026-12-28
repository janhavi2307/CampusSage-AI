
"""CampusSage AI: course-aware hybrid local RAG pipeline."""

from typing import Any
import re

import faiss
import numpy as np
import ollama
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "qwen2.5:1.5b"

CHUNK_SIZE = 110
CHUNK_OVERLAP = 25
DEFAULT_TOP_K = 5
DEFAULT_MIN_SCORE = 0.20
MAX_GENERATED_TOKENS = 800


def normalize_text(text: str) -> str:
    """Normalize whitespace without changing the original meaning."""
    return re.sub(r"\s+", " ", text).strip()


def normalize_title(text: str) -> str:
    """Normalize a course title for reliable matching."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return normalize_text(text)


def chunk_document(
    pages: list[dict[str, Any]],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Split document pages into smaller overlapping chunks."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size.")

    chunks = []
    step = chunk_size - overlap

    for page in pages:
        text = page.get("text", "").strip()

        if not text:
            continue

        words = text.split()
        start = 0

        while start < len(words):
            selected_words = words[start:start + chunk_size]

            if not selected_words:
                break

            chunks.append({
                "chunk_id": len(chunks),
                "page_number": int(page["page_number"]),
                "text": " ".join(selected_words),
                "word_count": len(selected_words),
            })

            if start + chunk_size >= len(words):
                break

            start += step

    return chunks


def detect_semester(question: str) -> int | None:
    """Detect semester references in a question."""

    text = question.lower()

    if re.search(
        r"\b(6th|sixth)\b|\bsemester\s*(?:vi|6)\b|\bsem\s*6\b",
        text,
    ):
        return 6

    if re.search(
        r"\b(5th|fifth)\b|\bsemester\s*(?:v|5)\b|\bsem\s*5\b",
        text,
    ):
        return 5

    return None


def is_course_list_question(question: str) -> bool:
    """Identify questions asking for semester subjects."""

    text = question.lower()

    keywords = (
        "subject",
        "subjects",
        "course",
        "courses",
        "curriculum",
        "what do we study",
        "what is taught",
        "list",
    )

    return any(word in text for word in keywords)


def is_practical_question(question: str) -> bool:
    """Identify questions asking specifically for practical courses."""

    text = question.lower()

    keywords = (
        "practical",
        "laboratory",
        "laboratories",
        "lab subjects",
        "lab courses",
        "lab work",
    )

    return any(word in text for word in keywords)


class CampusSageRAG:
    """Course-aware hybrid retrieval with local Ollama generation."""

    def __init__(
        self,
        embedding_model: str = EMBEDDING_MODEL,
        llm_model: str = LLM_MODEL,
    ):
        self.embedding_model_name = embedding_model
        self.llm_model = llm_model

        self.embedding_model = SentenceTransformer(
            self.embedding_model_name,
            device="cpu",
        )

        self.index = None
        self.chunks = []
        self.pages = []
        self.page_map = {}

        self.embedding_dimension = None
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None

        self.semester_courses = {
            5: [],
            6: [],
        }

    def _extract_semester_courses(self) -> None:
        """Extract course titles from semester examination headings."""

        self.semester_courses = {
            5: [],
            6: [],
        }

        pattern = re.compile(
            r"Semester\s*(VI|V|6|5)\s+"
            r"Examination\s+Scheme\s+"
            r"(.{2,140}?)\s+Scheme\b",
            re.IGNORECASE,
        )

        for page in self.pages:
            text = normalize_text(page.get("text", ""))
            match = pattern.search(text)

            if not match:
                continue

            semester_text = match.group(1).upper()
            semester = (
                6 if semester_text in ("VI", "6") else 5
            )

            title = normalize_text(match.group(2))

            title = re.sub(
                r"^(?:Teaching|Course)\s+",
                "",
                title,
                flags=re.IGNORECASE,
            )

            if not title or len(title) > 120:
                continue

            existing = {
                normalize_title(item["course"])
                for item in self.semester_courses[semester]
            }

            if normalize_title(title) not in existing:
                self.semester_courses[semester].append({
                    "course": title,
                    "page_number": int(page["page_number"]),
                    "text": text,
                })

    def build_index(
        self,
        pages: list[dict[str, Any]],
    ) -> dict[str, int]:
        """Create chunks, embeddings, FAISS and keyword indexes."""

        self.pages = pages

        self.page_map = {
            int(page["page_number"]): page.get("text", "").strip()
            for page in pages
        }

        self.chunks = chunk_document(pages)

        if not self.chunks:
            raise ValueError(
                "No extractable text was found in this document."
            )

        self._extract_semester_courses()

        texts = [
            chunk["text"]
            for chunk in self.chunks
        ]

        embeddings = self.embedding_model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        self.embedding_dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(
            self.embedding_dimension
        )

        self.index.add(embeddings)

        self.tfidf_vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=50000,
        )

        self.tfidf_matrix = (
            self.tfidf_vectorizer.fit_transform(texts)
        )

        return {
            "chunks": len(self.chunks),
            "pages": len({
                chunk["page_number"]
                for chunk in self.chunks
            }),
            "embedding_dimension": self.embedding_dimension,
        }

    def retrieve(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[dict[str, Any]]:
        """Combine semantic and keyword retrieval."""

        if self.index is None or self.tfidf_vectorizer is None:
            raise RuntimeError("Build the document index first.")

        question = question.strip()

        if not question:
            return []

        query_embedding = self.embedding_model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32,
        )

        semantic_scores, _ = self.index.search(
            query_embedding,
            len(self.chunks),
        )

        query_tfidf = self.tfidf_vectorizer.transform(
            [question]
        )

        lexical_scores = (
            self.tfidf_matrix @ query_tfidf.T
        ).toarray().ravel()

        combined = (
            0.60 * semantic_scores[0]
            + 0.40 * lexical_scores
        )

        ranked_indices = np.argsort(combined)[::-1]

        results = []

        for index in ranked_indices[:max(1, top_k)]:
            chunk = self.chunks[int(index)].copy()

            chunk["similarity"] = float(combined[index])
            chunk["semantic_similarity"] = float(
                semantic_scores[0][index]
            )
            chunk["lexical_similarity"] = float(
                lexical_scores[index]
            )

            results.append(chunk)

        return results

    def _semester_courses_for_question(
        self,
        question: str,
    ) -> list[dict[str, Any]]:
        """Find course titles explicitly mentioned in a question."""

        normalized_question = normalize_title(question)

        matches = []

        for semester in (5, 6):
            for course in self.semester_courses[semester]:
                normalized_course = normalize_title(
                    course["course"]
                )

                if (
                    normalized_course
                    and normalized_course in normalized_question
                ):
                    matches.append({
                        **course,
                        "semester": semester,
                    })

        return matches

    def _course_page_sources(
        self,
        course: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """
        Retrieve the course page and its continuation page when needed.

        Some syllabus entries continue onto the next PDF page.
        Include that page when the course-content section appears
        unfinished on the first page.
        """

        page_number = course["page_number"]

        page_text = self.page_map.get(
            page_number,
            course.get("text", ""),
        )

        if not page_text:
            return []

        selected_pages = [
            (page_number, page_text)
        ]

        normalized_page = normalize_text(page_text).lower()

        has_course_content = (
            "course content" in normalized_page
            or "unit 1" in normalized_page
        )

        has_reference_section = (
            "text/reference books" in normalized_page
            or "reference books" in normalized_page
        )

        last_words = normalized_page.rstrip()[-100:]

        appears_incomplete = (
            last_words.endswith((",", ":", "-", ";"))
            or bool(re.search(
                r"\b(and|or|with|including|such as|of|for|to)$",
                last_words,
            ))
        )

        if has_course_content and not has_reference_section:
            next_page_number = page_number + 1
            next_page_text = self.page_map.get(
                next_page_number,
                "",
            )

            if next_page_text:
                # Avoid accidentally adding a different course page.
                next_page_lower = normalize_text(
                    next_page_text
                ).lower()

                next_page_starts_new_course = bool(
                    re.search(
                        r"semester\s*(?:v|vi|5|6)\s+"
                        r"examination\s+scheme",
                        next_page_lower,
                    )
                )

                if not next_page_starts_new_course:
                    selected_pages.append((
                        next_page_number,
                        next_page_text,
                    ))

        sources = []

        for selected_number, selected_text in selected_pages:
            sources.append({
                "page_number": selected_number,
                "text": selected_text,
                "similarity": 1.0,
                "source_type": "matched_course_page",
                "course": course["course"],
            })

        return sources

    def _answer_semester_list(
        self,
        semester: int,
        practical_only: bool = False,
    ) -> dict[str, Any] | None:
        """Answer course-list questions using extracted headings."""

        courses = self.semester_courses.get(
            semester,
            [],
        )

        if practical_only:
            courses = [
                item
                for item in courses
                if re.search(
                    r"\b(lab|laboratory|practical)\b",
                    item["course"],
                    re.IGNORECASE,
                )
            ]

        if not courses:
            return None

        semester_label = (
            "Fifth" if semester == 5 else "Sixth"
        )

        if practical_only:
            heading = (
                f"The practical and laboratory courses identified "
                f"for the {semester_label} semester are:"
            )
        else:
            heading = (
                f"The {semester_label} semester courses identified "
                "in the uploaded document are:"
            )

        lines = [heading]
        sources = []

        for item in courses:
            lines.append(
                f"- {item['course']} [Page {item['page_number']}]"
            )

            sources.append({
                "page_number": item["page_number"],
                "text": item["text"],
                "similarity": 1.0,
                "source_type": "semester_heading",
            })

        return {
            "answer": "\n".join(lines),
            "sources": sources,
            "status": "answered",
            "retrieval_results": sources,
        }

    def _generate_grounded_answer(
        self,
        question: str,
        sources: list[dict[str, Any]],
    ) -> str:
        """Generate an answer strictly from supplied page passages."""

        context_parts = []

        for item in sources:
            context_parts.append(
                f"[Page {item['page_number']}]\n"
                f"{item['text']}"
            )

        context = "\n\n".join(context_parts)

        system_prompt = """
You are CampusSage AI, a private academic document assistant.

Rules:
1. Use ONLY the supplied document passages.
2. Never use outside knowledge or invent syllabus details.
3. Cite factual claims with [Page N].
4. Only cite page numbers supplied in the passages.
5. Do not confuse two different courses.
6. If the requested information is absent, say so clearly.
7. Organize syllabus explanations by unit when possible.
8. Be concise but cover all relevant units.
9. Do not repeat the same point unnecessarily.
"""

        user_prompt = f"""
DOCUMENT PASSAGES:

{context}

QUESTION:

{question}

Answer using only the supplied passages. Include the relevant page
citation for each unit or group of factual claims.
"""

        response = ollama.chat(
            model=self.llm_model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt.strip(),
                },
                {
                    "role": "user",
                    "content": user_prompt.strip(),
                },
            ],
            options={
                "temperature": 0.0,
                "num_predict": MAX_GENERATED_TOKENS,
            },
        )

        return response.message.content.strip()

    def answer_question(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = DEFAULT_MIN_SCORE,
    ) -> dict[str, Any]:
        """Answer questions using course-aware document retrieval."""

        question = question.strip()

        if not question:
            raise ValueError("Please enter a question.")

        if self.index is None:
            raise RuntimeError("Build the document index first.")

        semester = detect_semester(question)

        # Handle explicit semester course lists.
        if semester and is_course_list_question(question):
            semester_answer = self._answer_semester_list(
                semester,
                practical_only=is_practical_question(question),
            )

            if semester_answer:
                return semester_answer

        # Match an explicitly named course before general retrieval.
        matched_courses = self._semester_courses_for_question(
            question
        )

        if matched_courses:
            matched_courses.sort(
                key=lambda item: len(
                    normalize_title(item["course"])
                ),
                reverse=True,
            )

            matched_course = matched_courses[0]

            course_sources = self._course_page_sources(
                matched_course
            )

            if course_sources:
                answer = self._generate_grounded_answer(
                    question,
                    course_sources,
                )

                return {
                    "answer": answer,
                    "sources": course_sources,
                    "status": "answered",
                    "retrieval_results": course_sources,
                }

        # General hybrid retrieval for other questions.
        retrieved = self.retrieve(
            question,
            top_k=top_k,
        )

        relevant = [
            item
            for item in retrieved
            if item["similarity"] >= min_score
        ]

        if not relevant:
            return {
                "answer": (
                    "I couldn't find sufficient supporting information "
                    "in the uploaded document to answer this question."
                ),
                "sources": [],
                "status": "insufficient_evidence",
                "retrieval_results": retrieved,
            }

        answer = self._generate_grounded_answer(
            question,
            relevant,
        )

        return {
            "answer": answer,
            "sources": relevant,
            "status": "answered",
            "retrieval_results": retrieved,
        }
