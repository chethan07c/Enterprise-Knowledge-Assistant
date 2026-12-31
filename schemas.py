from pydantic import BaseModel, Field
from typing import List


class GeneratedAnswer(BaseModel):
    answer: str


class AssistantResponse(BaseModel):
    answer: str
    source: str
    pages: List[int]


class HandbookAnswer(BaseModel):
    answer: str = Field(
        description="Answer using only the handbook context. Preserve bracketed placeholders."
    )

    found_in_handbook: bool = Field(
        description="True only if the handbook context contains the requested information."
    )