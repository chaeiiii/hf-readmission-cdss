"""HEARTLINK local UI test only. All predictions and SHAP values are synthetic."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from app.s5_demo import CASES, MOCK_VERSION

FIXTURES = {
    ('DEMO-001', 'ADM-001'): (0.21, '일반관리군', [('sodium_first', '135.0', 0.75), ('has_af_prior', '1', 0.43)]),
    ('DEMO-002', 'ADM-002'): (0.45, '집중관리군', [('has_prior_admission', '1', 3.0), ('ecg_af_status', 'uncertain', 1.8), ('echo_lvef', '55', 1.0)]),
    ('DEMO-003', 'ADM-003'): (0.12, '일반관리군', []),
}

class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body):
        data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if self.path != '/predict':
            return self.reply(404, {'detail': 'Mock route not found'})
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 1_000_000:
                raise ValueError('Invalid body length')
            payload = json.loads(self.rfile.read(length))
            key = (payload['subject_id'], payload['hadm_id'])
            if not all(isinstance(x, str) for x in key):
                raise ValueError('Invalid IDs')
        except (ValueError, KeyError, TypeError):
            return self.reply(400, {'detail': 'Invalid mock request'})
        if key in CASES:
            print(f'MOCK ONLY: {key[0]} / {key[1]}', flush=True)
            return self.reply(200, CASES[key]['result'])
        if key not in FIXTURES:
            return self.reply(404, {'detail': 'Unknown demo admission'})
        probability, group, features = FIXTURES[key]
        print(f'MOCK ONLY: {key[0]} / {key[1]}', flush=True)
        return self.reply(200, {
            'subject_id': key[0], 'hadm_id': key[1],
            'model_version': MOCK_VERSION,
            'readmission_probability': probability,
            'management_group': group, 'threshold': 0.30,
            'top_features': [dict(feature=n, feature_value=v, shap_value_pp=p, direction='increase') for n,v,p in features],
            'shap_status': 'computed' if features else 'not_computed',
            'shap_base_probability': None, 'shap_reconstruction_error': None,
        })

if __name__ == '__main__':
    print('HEARTLINK MOCK ONLY - synthetic outputs, not for clinical use', flush=True)
    print('Listening on http://127.0.0.1:8010', flush=True)
    with ThreadingHTTPServer(('127.0.0.1', 8010), Handler) as server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
