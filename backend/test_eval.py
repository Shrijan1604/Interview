import sys
import os

# Add the current directory to sys.path to ensure 'app' can be found
sys.path.append(os.getcwd())

from app.services.evaluation_engine import evaluation_engine

topic = 'Database Indexing'
question = 'Explain B-tree indexing trade-offs in OLTP databases.'
reference_answer = 'B-tree indexes provide logarithmic lookup and efficient range scans due to sorted key organization. In OLTP they often reduce read latency, but every insert, update, or delete can trigger index maintenance such as page splits and rebalancing, increasing write amplification. Composite indexes must align with predicate order because left-prefix behavior determines usability. Selectivity and workload distribution matter: high-cardinality filtered columns benefit most, while low-selectivity indexes can be wasteful. Engineers should use query plans, cardinality statistics, and read/write ratios to tune index choices and avoid over-indexing costs in storage, CPU, and lock contention.'
answer = 'B-tree indexes speed up point lookups and range scans because keys are stored in sorted pages with logarithmic traversal. They improve read latency, but writes become more expensive due to page splits, rebalancing, and additional maintenance. Composite indexes should match predicate order, otherwise left-prefix rules reduce usefulness. For example, an index on (user_id, created_at) helps user-scoped time queries. Over-indexing increases storage and write amplification, so production tuning should use query plans, cardinality, and workload-specific read/write ratios.'

print("Starting evaluation...")
payload = evaluation_engine.evaluate_answer_sync(
    topic=topic,
    question=question,
    reference_answer=reference_answer,
    answer=answer
)

print('overall', payload['overall'])
print('scores', payload['scores'])
print('confidence', payload['confidence'])
print('issues', payload['detected_issues'])
