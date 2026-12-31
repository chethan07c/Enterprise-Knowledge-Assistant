
from pydantic import BaseModel
from typing import List


class GeneratedAnswer(BaseModel):
    answer: str


class AssistantResponse(BaseModel):
    answer: str
    source: str
    pages: List[int]
    