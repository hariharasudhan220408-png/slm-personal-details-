import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PROFILE_PATH = BASE_DIR / "dataset_v2" / "dataset" / "profile.json"
DEFAULT_QA_PATH = BASE_DIR / "dataset_v2" / "dataset" / "qa_dataset.jsonl"

CONTACT_KEYWORDS = {"phone", "number", "mobile", "call", "email", "mail", "contact"}
UNKNOWN_FALLBACK = (
    "That information has not been provided in Hariharasudhan's profile."
)


def load_profile(path: Path = DEFAULT_PROFILE_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_qa_pairs(path: Path = DEFAULT_QA_PATH) -> list[dict[str, str]]:
    pairs: list[dict[str, str]] = []
    if not path.exists():
        return pairs
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            msgs = record.get("messages", [])
            user_msg = next((m["content"] for m in msgs if m["role"] == "user"), "")
            asst_msg = next((m["content"] for m in msgs if m["role"] == "assistant"), "")
            if user_msg and asst_msg:
                pairs.append({"question": user_msg, "answer": asst_msg})
    return pairs


def flatten_profile_facts(profile: dict[str, Any]) -> list[dict[str, str]]:
    """Convert structured profile.json into searchable fact chunks."""
    facts: list[dict[str, str]] = []

    pd = profile.get("personal_details", {})
    facts.append({
        "topic": "personal_details",
        "text": (
            f"Name: {pd.get('full_name', '')}. "
            f"Age: {pd.get('age', '')}. "
            f"Date of birth: {pd.get('date_of_birth', '')}. "
            f"Title: {pd.get('professional_title_on_resume', '')}. "
            f"Languages: {', '.join(pd.get('languages', []))}. "
            f"Hobbies and interests: {', '.join(pd.get('hobbies_and_interests', []))}."
        ),
    })
    facts.append({
        "topic": "contact",
        "text": f"Phone: {pd.get('phone', '')}. Email: {pd.get('email', '')}.",
    })

    edu = profile.get("education", {})
    facts.append({
        "topic": "education",
        "text": (
            f"College: {edu.get('college', '')}. "
            f"Degree: {edu.get('degree', '')} in {edu.get('department', '')}. "
            f"Current year: {edu.get('current_year', '')} ({edu.get('status', '')}). "
            f"CGPA: {edu.get('cgpa', '')}. "
            f"Expected graduation year: {edu.get('expected_graduation_year', '')}."
        ),
    })

    if profile.get("professional_summary"):
        facts.append({
            "topic": "summary",
            "text": " ".join(profile["professional_summary"]),
        })

    if profile.get("coursework_and_skills"):
        facts.append({
            "topic": "coursework",
            "text": "Coursework and skills: " + ", ".join(profile["coursework_and_skills"]) + ".",
        })

    ts = profile.get("technical_skills", {})
    facts.append({
        "topic": "technical_skills",
        "text": (
            f"Programming languages: {', '.join(ts.get('programming_languages', []))}. "
            f"AI and ML: {', '.join(ts.get('ai_and_ml', []))}. "
            f"Data visualization: {', '.join(ts.get('data_visualization', []))}. "
            f"3D design: {', '.join(ts.get('3d_design', []))}."
        ),
    })

    for proj in profile.get("projects", []):
        facts.append({
            "topic": "projects",
            "text": (
                f"Project: {proj.get('name', '')}. "
                f"Description: {proj.get('description', '')} "
                f"Technologies: {', '.join(proj.get('technologies', []))}."
            ),
        })

    cg = profile.get("career_goals", {})
    facts.append({
        "topic": "career_goals",
        "text": (
            f"Career goal: {cg.get('stated_goal', '')}. "
            f"Internship status: {cg.get('internship_status', '')}"
        ),
    })

    op = profile.get("online_profiles", {})
    linkedin = op.get("linkedin") or "Not provided"
    facts.append({
        "topic": "online_profiles",
        "text": f"GitHub: {op.get('github', '')}. LinkedIn: {linkedin}.",
    })

    ie = profile.get("internship_and_experience", {})
    facts.append({
        "topic": "experience",
        "text": (
            f"Completed internships: {len(ie.get('completed_internships', []))}. "
            f"Status: {ie.get('resume_statement', '')}"
        ),
    })

    return facts


STOPWORDS = {
    "what", "is", "your", "are", "do", "you", "the", "a", "an",
    "in", "on", "of", "to", "for", "tell", "me", "about", "which", "when",
}


def _tokenize(text: str) -> list[str]:
    tokens = [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]
    bigrams = [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    return tokens + bigrams


class _SimpleTfidfIndex:
    """Lightweight pure-Python TF-IDF cosine similarity index."""

    def __init__(self, docs: list[str]) -> None:
        self.doc_tokens = [_tokenize(d) for d in docs]
        n_docs = len(self.doc_tokens)
        df: Counter[str] = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        self.idf = {
            term: math.log((1 + n_docs) / (1 + count)) + 1.0
            for term, count in df.items()
        }
        self.doc_vecs = [self._vectorize(toks) for toks in self.doc_tokens]

    def _vectorize(self, toks: list[str]) -> dict[str, float]:
        tf = Counter(toks)
        vec = {t: (c / max(len(toks), 1)) * self.idf.get(t, 1.0) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, top_k: int = 3) -> list[tuple[int, float]]:
        q_vec = self._vectorize(_tokenize(query))
        scores = []
        for idx, d_vec in enumerate(self.doc_vecs):
            sim = sum(q_vec[t] * d_vec[t] for t in q_vec if t in d_vec)
            scores.append((idx, sim))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


class PersonalSLMAssistant:
    """Grounded personal Q&A assistant with optional local Hugging Face SLM."""

    def __init__(
        self,
        profile_path: Path = DEFAULT_PROFILE_PATH,
        qa_path: Path = DEFAULT_QA_PATH,
        slm_model_name: str | None = None,
    ) -> None:
        self.profile = load_profile(profile_path)
        self.qa_pairs = load_qa_pairs(qa_path)
        self.facts = flatten_profile_facts(self.profile)
        self.slm_model_name = slm_model_name
        self._pipeline = None

        qa_texts = [p["question"] for p in self.qa_pairs]
        self._qa_index = _SimpleTfidfIndex(qa_texts) if qa_texts else None

        fact_texts = [f["text"] for f in self.facts]
        self._fact_index = _SimpleTfidfIndex(fact_texts) if fact_texts else None

    def _is_asking_for_contact(self, query: str) -> bool:
        tokens = set(re.findall(r"[a-z]+", query.lower()))
        return bool(tokens & CONTACT_KEYWORDS)

    def retrieve_qa(self, query: str, top_k: int = 3) -> list[tuple[dict[str, str], float]]:
        if self._qa_index is None:
            return []
        return [(self.qa_pairs[i], score) for i, score in self._qa_index.search(query, top_k)]

    def retrieve_facts(self, query: str, top_k: int = 3) -> list[tuple[dict[str, str], float]]:
        if self._fact_index is None:
            return []
        allow_contact = self._is_asking_for_contact(query)
        results = []
        for i, score in self._fact_index.search(query, top_k):
            fact = self.facts[i]
            if fact["topic"] == "contact" and not allow_contact:
                continue
            results.append((fact, score))
        return results

    def _load_slm(self):
        if self._pipeline is None and self.slm_model_name:
            from transformers import pipeline

            self._pipeline = pipeline(
                "text-generation",
                model=self.slm_model_name,
                device_map="auto",
            )
        return self._pipeline

    def answer(self, query: str, use_slm: bool = False) -> dict[str, Any]:
        query = query.strip()
        if not query:
            return {"answer": "Please ask a question about Hariharasudhan.", "mode": "grounded", "score": 0.0}

        qa_matches = self.retrieve_qa(query, top_k=3)
        fact_matches = self.retrieve_facts(query, top_k=3)

        best_qa, best_qa_score = qa_matches[0] if qa_matches else (None, 0.0)
        best_fact_score = fact_matches[0][1] if fact_matches else 0.0

        if use_slm and self.slm_model_name:
            context_lines = [f["text"] for f, _ in fact_matches]
            system_prompt = self.profile["profile_metadata"]["grounding_rule"]
            prompt = (
                f"System: {system_prompt}\n"
                f"Context:\n" + "\n".join(f"- {line}" for line in context_lines) + "\n"
                f"User: {query}\nAssistant:"
            )
            pipe = self._load_slm()
            out = pipe(prompt, max_new_tokens=120, do_sample=False)
            generated = out[0]["generated_text"].split("Assistant:")[-1].strip()
            return {"answer": generated, "mode": f"slm:{self.slm_model_name}", "score": best_fact_score}

        if best_qa and best_qa_score >= 0.55:
            return {"answer": best_qa["answer"], "mode": "qa_retrieval", "score": best_qa_score}

        if fact_matches and best_fact_score >= 0.15:
            combined = " ".join(f["text"] for f, score in fact_matches if score >= 0.15)
            return {"answer": combined, "mode": "fact_retrieval", "score": best_fact_score}

        return {"answer": UNKNOWN_FALLBACK, "mode": "fallback", "score": 0.0}


if __name__ == "__main__":
    assistant = PersonalSLMAssistant()
    print("Hariharasudhan Personal SLM Assistant (type 'exit' to quit)")
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"exit", "quit"}:
            break
        res = assistant.answer(q)
        print(f"Assistant [{res['mode']}]: {res['answer']}")
