from schemas import AssistantResponse

response = AssistantResponse(
    answer="Employees receive [20 days] of PTO.",
    source="Employee-Handbook.pdf",
    pages=[27, 28]
)

print(response)
print(response.model_dump())
print(response.model_dump_json())
