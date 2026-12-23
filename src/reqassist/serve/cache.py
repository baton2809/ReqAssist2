"""Кэш результатов в памяти процесса: ключ - хеш документа, чеклиста и версии промпта.

Хранится только готовый результат, на диск ничего не пишется. При нескольких репликах
кэш нужно вынести в общее хранилище (Redis), иначе у каждой реплики будет свой.
"""

import time
from collections import OrderedDict


class TTLCache:
    def __init__(self, ttl: float, size: int):
        self.ttl, self.size = ttl, size
        self.data: OrderedDict[str, tuple[float, dict]] = OrderedDict()

    def get(self, key: str) -> dict | None:
        entry = self.data.get(key)
        if entry is None:
            return None
        stored, value = entry
        if time.monotonic() - stored > self.ttl:
            del self.data[key]
            return None
        self.data.move_to_end(key)
        return value

    def put(self, key: str, value: dict) -> None:
        self.data[key] = (time.monotonic(), value)
        self.data.move_to_end(key)
        while len(self.data) > self.size:
            self.data.popitem(last=False)

    def __len__(self) -> int:
        return len(self.data)
