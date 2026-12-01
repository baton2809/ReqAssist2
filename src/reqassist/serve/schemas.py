"""Модели запроса проверки."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class ChecklistItemIn(BaseModel):
    id: str = Field(min_length=1, max_length=20)
    text: str = Field(min_length=1, max_length=2000)


class ValidationRequest(BaseModel):
    html: str | None = Field(default=None, description="HTML страницы, как его отдаёт Confluence")
    text: str | None = Field(default=None, description="уже нормализованный текст БТ")
    checklist: list[ChecklistItemIn] | None = Field(
        default=None, max_length=100, description="свой чеклист; по умолчанию - чеклист сервиса"
    )
    mode: Literal["single", "split3"] = "single"

    @model_validator(mode="after")
    def one_document(self) -> "ValidationRequest":
        if bool(self.html) == bool(self.text):
            raise ValueError("нужно ровно одно из полей html и text")
        return self

    def size(self) -> int:
        return len(self.html or self.text or "")
