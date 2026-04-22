export default function Composer({ value, onChange, onSubmit, placeholder, disabled }) {
  return (
    <form className="composer" onSubmit={onSubmit}>
      <textarea
        value={value}
        onChange={(event) => onChange(event.target.value)}
        className="composer-input"
        placeholder={placeholder}
        disabled={disabled}
        rows={4}
      />
      <button type="submit" className="composer-button" disabled={disabled || !value.trim()}>
        Send
      </button>
    </form>
  );
}
