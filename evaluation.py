from agent import graph
from langchain_core.messages import HumanMessage

test_cases = [
    {
        "question": "How many days of annual leave can employees take?",
        "expected": ["[20 days]", "Paid Time Off"],
        "test": "Annual leave retrieval"
    },
    {
        "question": "How much sick leave do employees receive?",
        "expected": ["[one week]", "[paid]"],
        "test": "Sick leave retrieval"
    },
    {
        "question": "What are the company's working hours?",
        "expected": ["[9 a.m. to 7 p.m. on weekdays]"],
        "test": "Working hours retrieval"
    },
    {
        "question": "What is the work-from-home policy?",
        "expected": ["[one day per week]", "[two days]"],
        "test": "WFH policy retrieval"
    },
    {
        "question": "Who won the FIFA World Cup in 2022?",
        "expected": ["I could not find this information"],
        "test": "Unrelated question rejection"
    }
]

passed = 0
failed = 0

for case in test_cases:

    print("\n" + "=" * 60)
    print("Test:", case["test"])

    result = graph.invoke({
        "messages": [
            HumanMessage(content=case["question"])
        ]
    })

    answer = result["messages"][-1].content

    print("Question:", case["question"])
    print("Answer:", answer)

    # Check expected content
    if all(
        keyword.lower() in answer.lower()
        for keyword in case["expected"]
    ):
        print("Result: PASS")
        passed += 1
    else:
        print("Result: FAIL")
        failed += 1

print("\n" + "=" * 60)
print("EVALUATION SUMMARY")
print("Total tests:", len(test_cases))
print("Passed:", passed)
print("Failed:", failed)

score = (passed / len(test_cases)) * 100

print(f"Evaluation score: {score:.2f}%")