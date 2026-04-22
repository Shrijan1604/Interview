import { useMemo, useState } from "react";

import { evaluateAnswer, generateQuestion } from "./api";
import ChatBubble from "./components/ChatBubble";
import Composer from "./components/Composer";
import ResultsDashboard from "./components/ResultsDashboard";

function buildMessage(role, text) {
  return {
    id: `${Date.now()}-${Math.random()}`,
    role,
    text
  };
}

export default function App() {
  const [messages, setMessages] = useState([
    buildMessage("system", "Enter a technical topic. I will generate a high-quality interview question for you.")
  ]);
  const [inputValue, setInputValue] = useState("");
  const [sessionId, setSessionId] = useState("");
  const [phase, setPhase] = useState("topic");
  const [loadingQuestion, setLoadingQuestion] = useState(false);
  const [loadingEvaluation, setLoadingEvaluation] = useState(false);
  const [evaluation, setEvaluation] = useState(null);

  const loading = loadingQuestion || loadingEvaluation;

  const placeholder = useMemo(() => {
    if (phase === "topic") {
      return "Example: Normalization in DBMS";
    }
    if (phase === "answer") {
      return "Write your technical answer with reasoning and examples.";
    }
    return "Start a new topic using the button below.";
  }, [phase]);

  async function handleSubmit(event) {
    event.preventDefault();
    const value = inputValue.trim();
    if (!value || loading || phase === "done") {
      return;
    }

    setMessages((prev) => [...prev, buildMessage("user", value)]);
    setInputValue("");

    if (phase === "topic") {
      setLoadingQuestion(true);
      try {
        const result = await generateQuestion(value);
        setSessionId(result.session_id);
        setPhase("answer");
        setMessages((prev) => [
          ...prev,
          buildMessage("system", `Question: ${result.question}`),
          buildMessage("system", "Now submit your answer, and I will evaluate it across 7 technical metrics.")
        ]);
      } catch (error) {
        setMessages((prev) => [...prev, buildMessage("system", `Error: ${error.message}`)]);
      } finally {
        setLoadingQuestion(false);
      }
      return;
    }

    if (phase === "answer") {
      setLoadingEvaluation(true);
      try {
        const result = await evaluateAnswer(sessionId, value);
        setEvaluation(result);
        setPhase("done");
        setMessages((prev) => [...prev, buildMessage("system", "Evaluation complete. Review the dashboard for a full breakdown.")]);
      } catch (error) {
        setMessages((prev) => [...prev, buildMessage("system", `Error: ${error.message}`)]);
      } finally {
        setLoadingEvaluation(false);
      }
    }
  }

  function startNewRound() {
    setPhase("topic");
    setSessionId("");
    setEvaluation(null);
    setInputValue("");
    setMessages([
      buildMessage("system", "Enter a technical topic. I will generate a high-quality interview question for you.")
    ]);
  }

  return (
    <main className="app-shell">
      <section className="chat-panel">
        <header className="top-bar">
          <h1>AI Technical Answer Evaluator</h1>
          <p>Topic → Question Generation → Answer Evaluation</p>
        </header>

        <div className="chat-log">
          {messages.map((message) => (
            <ChatBubble key={message.id} role={message.role} text={message.text} />
          ))}
          {loadingQuestion && <ChatBubble role="system" text="Generating question with Groq..." />}
          {loadingEvaluation && <ChatBubble role="system" text="Evaluating answer using NLP + BERT models..." />}
        </div>

        <Composer
          value={inputValue}
          onChange={setInputValue}
          onSubmit={handleSubmit}
          placeholder={placeholder}
          disabled={loading || phase === "done"}
        />

        <div className="actions">
          <button type="button" className="ghost-button" onClick={startNewRound}>
            Start New Topic
          </button>
        </div>
      </section>

      <ResultsDashboard evaluation={evaluation} />
    </main>
  );
}
