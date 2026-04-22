from dataclasses import dataclass
from threading import Lock
from typing import Dict, Optional
from uuid import uuid4


@dataclass
class SessionContext:
    topic: str
    question: str
    reference_answer: str


class SessionStore:
    def __init__(self) -> None:
        self._sessions: Dict[str, SessionContext] = {}
        self._lock = Lock()

    def create_session(self, topic: str, question: str, reference_answer: str) -> str:
        session_id = str(uuid4())
        context = SessionContext(
            topic=topic,
            question=question,
            reference_answer=reference_answer,
        )
        with self._lock:
            self._sessions[session_id] = context
        return session_id

    def get_session(self, session_id: str) -> Optional[SessionContext]:
        with self._lock:
            return self._sessions.get(session_id)


session_store = SessionStore()
