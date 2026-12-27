import unittest
import json
from pathlib import Path
from fastapi.testclient import TestClient
from predict_api import app

class TestService(unittest.TestCase):
    def test_replay(self):
        client = TestClient(app)
        for row in json.loads(Path(__file__).with_name("forecasts.json").read_bytes())["2025"]["players"]:
            data = {k: row[k] for k in ("cost","minutes","ga","age","league","role")}
            response = client.post("/predict", json=data)
            self.assertEqual(response.json()["forecast_eur_m"],row["forecast"])
        self.assertEqual(client.post("/predict",json=dict(data,minutes=0)).status_code,422)

    def test_monitoring(self):
        with TestClient(app) as client:
            self.assertEqual(client.get('/health').json()['model'], 'ridge')
            before = client.get('/metrics').json()['requests'].get('4xx', 0)
            self.assertEqual(client.post('/predict', json={}).status_code, 422)
            self.assertEqual(client.get('/metrics').json()['requests']['4xx'], before+1)

    def test_browser_origin(self):
        with TestClient(app) as client:
            for origin, expected in [('https://jasonbinong.github.io', 200), ('https://example.org', 400)]:
                result = client.options('/predict', headers={'Origin': origin, 'Access-Control-Request-Method':'POST', 'Access-Control-Request-Headers':'content-type'})
                self.assertEqual(result.status_code, expected)
                self.assertEqual(result.headers.get('access-control-allow-origin'), origin if expected==200 else None)
