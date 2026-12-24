"""Batched, grounded attribute selection using the official DeepSeek endpoint."""
import json
import os
import subprocess
import time
from hashlib import sha256
from pathlib import Path

import requests

from .data import write

URL = 'https://api.deepseek.com/chat/completions'
MODEL = 'deepseek-flash'
SYSTEM = """Select the most informative observed flow attributes for each independent
microcluster. Each item contains [field=value, fraction in this cluster, fraction
in the candidate population]. Prefer distinctive evidence covering interaction,
traffic intensity, asymmetry and recurrence. Avoid redundant measurements.
Return a JSON object mapping each input key to 3-7 distinct ZERO-BASED indices
from its own list. Example: {"m0":[0,1,4,6],"m1":[2,4,5]}.
Include every provided key exactly once. No commentary or attack names."""


def api_key():
    if os.getenv('DEEPSEEK_API_KEY'):
        return os.environ['DEEPSEEK_API_KEY']
    if os.name == 'nt':
        path = Path(os.environ['LOCALAPPDATA'])/'CGCD-Traffic'/'deepseek.dpapi'
        if path.is_file():
            script = """
            $ErrorActionPreference = 'Stop'
            $file = Join-Path $env:LOCALAPPDATA 'CGCD-Traffic\\deepseek.dpapi'
            $secret = Get-Content -LiteralPath $file | ConvertTo-SecureString
            [System.Net.NetworkCredential]::new('', $secret).Password
            """
            # Windows PowerShell must use its own Security module when launched by pwsh 7.
            shell = Path(os.environ['SystemRoot'])/'System32/WindowsPowerShell/v1.0/powershell.exe'
            env = {k:v for k,v in os.environ.items() if k.upper() != 'PSMODULEPATH'}
            return subprocess.check_output(
                [str(shell),'-NoProfile','-NonInteractive','-Command',script],
                env=env, creationflags=subprocess.CREATE_NO_WINDOW, text=True).strip()
    raise RuntimeError('Set DEEPSEEK_API_KEY to enable deepseek-flash')


def decode(answer, batch):
    if not isinstance(answer, dict) or answer.keys() != batch.keys():
        raise ValueError('Microcluster response keys do not match the batch')
    selected = {}
    for key, indices in answer.items():
        values = batch[key]
        if (not isinstance(indices, list) or not 3 <= len(indices) <= 7 or
                not all(type(i) is int and 0 <= i < len(values) for i in indices) or
                len(set(indices)) != len(indices)):
            raise ValueError('Invalid microcluster term indices')
        selected[key] = [values[i][0] for i in indices]
    return selected


def request_batch(session, batch):
    body = dict(model=MODEL, thinking={'type':'disabled'}, temperature=0,
                response_format={'type':'json_object'}, max_tokens=800,
                messages=[dict(role='system',content=SYSTEM),
                          dict(role='user',content=json.dumps(batch,separators=(',',':')))])
    for attempt in range(3):
        try:
            response = session.post(URL, json=body, timeout=(10,90), allow_redirects=False)
            response.raise_for_status()
            result = response.json()
            return decode(json.loads(result['choices'][0]['message']['content']), batch)
        except (requests.RequestException, ValueError, KeyError, TypeError, IndexError) as exc:
            if isinstance(exc, requests.HTTPError) and exc.response.status_code in (400,401,402,403):
                raise
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def enrich(descriptions, cache):
    cache.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        for offset in range(0, len(descriptions), 8):
            rows = descriptions[offset:offset+8]
            batch = {f'm{i}': [[word, stats['fraction'], stats['background']]
                                for word,stats in list(row['profile'].items())[:10]]
                     for i,row in enumerate(rows)}
            digest = sha256((MODEL+SYSTEM+json.dumps(batch)).encode()).hexdigest()
            path = cache / (digest+'.json')
            if path.exists():
                selected = json.loads(path.read_text(encoding='utf8'))
            else:
                if 'Authorization' not in session.headers:
                    session.headers['Authorization'] = 'Bearer '+api_key()
                selected = request_batch(session,batch)
                write(path, selected)
            for i,row in enumerate(rows):
                row['terms'] = selected[f'm{i}']
            print(f'{MODEL}: {offset+len(rows)}/{len(descriptions)} descriptors',flush=True)
