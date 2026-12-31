from agent import graph
from langchain_core.messages import HumanMessage


test_cases = [
    {
        "test": "Annual leave",
        "question": "How many days of annual leave can employees take?",
        "expected": ["[20 days]", "paid time off"],
        "page": 27,
        "expected_found": True
    },
    {
        "test": "Sick leave",
        "question": "How much sick leave do employees receive?",
        "expected": ["[one week]", "[paid]"],
        "page": 28,
        "expected_found": True
    },
    {
        "test": "Working hours",
        "question": "What are the company's working hours?",
        "expected": ["[9 a.m. to 7 p.m."],
        "page": 26,
        "expected_found": True
    },
    {
        "test": "WFH policy",
        "question": "What is the work-from-home policy?",
        "expected": ["[one day per week", "[two days]"],
        "page": 23,
        "expected_found": True
    },
    {
        "test": "Referral bonus",
        "question": "How much is the referral bonus?",
        "expected": ["[$3000]"],
        "page": 5,
        "expected_found": True
    },
    {
        "test": "Bereavement leave",
        "question": "How many days of bereavement leave do I get?",
        "expected": ["[three days]"],
        "page": 29,
        "expected_found": True
    },
    {
        "test": "Parental leave",
        "question": "How long is maternity leave?",
        "expected": ["[three months]"],
        "page": 30,
        "expected_found": True
    },
    {
        "test": "Out of scope",
        "question": "Who won the FIFA World Cup in 2022?",
        "expected": ["I could not find this information"],
        "page": None,
        "expected_found": False
    }
]


answer_passed = 0
page_passed = 0
found_passed = 0
passed = 0

total = len(test_cases)


for case in test_cases:

    print("\n" + "=" * 60)
    print("Test:", case["test"])

    result = graph.invoke({
        "messages": [
            HumanMessage(content=case["question"])
        ]
    })

    answer = result["messages"][-1].content

    sources = result.get("sources", [])

    pages = sorted({
        item["page"] for item in sources
    })

    found = result.get("found")

    # Check answer keywords
    answer_ok = all(
        keyword.lower() in answer.lower()
        for keyword in case["expected"]
    )

    # Check expected page
    page_ok = (
        case["page"] is None
        or case["page"] in pages
    )

    # Check structured output
    found_ok = found == case["expected_found"]

    # Count passed checks
    answer_passed += answer_ok
    page_passed += page_ok
    found_passed += found_ok

    if answer_ok and page_ok and found_ok:
        passed += 1

    print("Question:", case["question"])
    print("Answer:", answer)
    print("Retrieved pages:", pages)
    print("Found flag:", found)

    print(
        "Answer check:",
        "PASS" if answer_ok else "FAIL"
    )

    print(
        "Page check:",
        "PASS" if page_ok else "FAIL"
    )

    print(
        "Structured output check:",
        "PASS" if found_ok else "FAIL"
    )


# Evaluation summary
print("\n" + "=" * 60)
print("EVALUATION SUMMARY")
print("=" * 60)

print("Total tests:", total)
print("Fully passed:", passed)
print("Fully failed:", total - passed)

print(
    f"Answer keyword accuracy: "
    f"{answer_passed / total * 100:.2f}%"
)

print(
    f"Page retrieval accuracy: "
    f"{page_passed / total * 100:.2f}%"
)

print(
    f"Structured output accuracy: "
    f"{found_passed / total * 100:.2f}%"
)

print(
    f"Overall pass rate: "
    f"{passed / total * 100:.2f}%"
)

print("=" * 60)