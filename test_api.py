from fastapi.testclient import TestClient
from app.main import app
import sys

client = TestClient(app)

for topic in ['Normalization in DBMS', 'AI', '']:
    try:
        r = client.post('/api/question', json={'topic': topic})
        print(f'TOPIC: {repr(topic)} STATUS: {r.status_code}')
        print(f'BODY: {r.text[:100]}...')
    except Exception as e:
        print(f'TOPIC: {repr(topic)} ERROR: {str(e)}')
