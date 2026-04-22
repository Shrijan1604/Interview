function scoreTone(score) {
  if (score >= 85) {
    return "high";
  }
  if (score >= 65) {
    return "medium";
  }
  return "low";
}

export default function ResultsDashboard({ evaluation }) {
  if (!evaluation) {
    return (
      <aside className="results-panel empty">
        <h2>Evaluation Dashboard</h2>
        <p>Submit your answer to see the scoring breakdown.</p>
      </aside>
    );
  }

  const entries = Object.entries(evaluation.metrics);

  return (
    <aside className="results-panel ready">
      <h2>Evaluation Dashboard</h2>
      <div className="overall-score">Overall Score: {evaluation.overall_score.toFixed(2)}</div>
      <p className="summary-text">{evaluation.summary}</p>

      <div className="metric-grid">
        {entries.map(([metric, score]) => {
          const tone = scoreTone(score);
          return (
            <div key={metric} className={`metric-card ${tone}`}>
              <div className="metric-head">
                <span>{metric}</span>
                <strong>{score.toFixed(2)}</strong>
              </div>
              <div className="metric-track">
                <div className="metric-fill" style={{ width: `${Math.max(2, score)}%` }} />
              </div>
              <p>{evaluation.feedback[metric]}</p>
            </div>
          );
        })}
      </div>
    </aside>
  );
}
