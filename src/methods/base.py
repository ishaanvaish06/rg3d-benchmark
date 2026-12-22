from abc import ABC, abstractmethod


class BaseRAGMethod(ABC):
    @abstractmethod
    def index(self, docs: list[dict], version: str) -> None:
        pass

    @abstractmethod
    def apply_event(self, event: dict, version: str) -> None:
        pass

    @abstractmethod
    def answer(self, question: str, version: str) -> dict:
        pass
