export default function ChatBubble({ role, text }) {
  return (
    <div className={`chat-row ${role}`}>
      <div className="chat-bubble">{text}</div>
    </div>
  );
}
