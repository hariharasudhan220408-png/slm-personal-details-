from chatbot import PersonalSLMAssistant, UNKNOWN_FALLBACK

TEST_CASES = [
    ("What is your name?", "Hariharasudhan", True),
    ("Which college do you attend?", "Kathir College of Engineering", True),
    ("What is your CGPA?", "8.0", True),
    ("What programming languages do you know?", "Python", True),
    ("What is your GitHub?", "github.com/hariharasudhan220408", True),
    ("What is your age?", "20", True),
    ("What is your date of birth?", "4-8-2006", True),
    ("What is your LinkedIn URL?", "not", False),
]


def main() -> None:
    assistant = PersonalSLMAssistant()
    passed = 0
    for question, expected_substr, is_known in TEST_CASES:
        res = assistant.answer(question)
        ans = res["answer"]
        ok = expected_substr.lower() in ans.lower()
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        kind = "KNOWN" if is_known else "UNKNOWN"
        print(f"[{status}] ({kind}) Q: {question}\n       A: {ans} [{res['mode']}]")
    print(f"\nPassed {passed}/{len(TEST_CASES)} evaluation checks.")


if __name__ == "__main__":
    main()
