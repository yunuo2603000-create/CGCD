"""Controlled traffic vocabulary. All bin edges and category lists come from C."""
import json
import os
from hashlib import sha256

import numpy as np
import requests

from .data import CAT, write
from . import deepseek

FIELDS = ('dur', 'rate', 'spkts', 'dpkts', 'sbytes', 'dbytes', 'sload', 'dload',
          'sinpkt', 'dinpkt', 'ct_srv_src', 'ct_dst_ltm', 'ct_dst_src_ltm',
          'ct_src_dport_ltm', 'ct_dst_sport_ltm', 'ct_srv_dst')
LEVELS = ('zero', 'low', 'medium', 'high', 'extreme')


def attributes(frame):
    values = {name: frame[name].fillna(0).to_numpy(float) for name in FIELDS}
    for unit in ('bytes', 'pkts'):
        sent, received = values['s'+unit], values['d'+unit]
        values['outbound_'+unit+'_share'] = sent / np.maximum(sent+received, 1)
    return values


class Templates:
    def __init__(self, context):
        self.categories = {name: sorted(set(context[name].astype(str))) for name in CAT}
        self.edges = {}
        for field, column in attributes(context).items():
            positive = column[column > 0]
            self.edges[field] = (np.quantile(positive, [.25, .75, .95]).tolist()
                                 if len(positive) else [0., 0., 0.])
        self.vocab = ['<pad>']
        for field, words in self.categories.items():
            self.vocab.extend(f'{field}={word}' for word in ['<other>', *words])
        for field in self.edges:
            self.vocab.extend(f'{field}={level}' for level in LEVELS)

    def encode(self, frame):
        columns = []
        offset = 1
        for field, categories in self.categories.items():
            lookup = {value: i+1 for i, value in enumerate(categories)}
            code = frame[field].astype(str).map(lookup).fillna(0).to_numpy(int)
            columns.append(offset + code)
            offset += len(categories)+1
        for field, values in attributes(frame).items():
            bins = np.searchsorted(self.edges[field], values, side='left') + 1
            columns.append(offset + np.where(values > 0, bins, 0))
            offset += len(LEVELS)
        return np.column_stack(columns).astype(np.int64)


PROMPT = """Select the most distinctive observed network behavior attributes for one
microcluster. Values are proportions within the group, with background proportions
in the candidate pool. Consider direction, interaction, intensity and recurrence
together. Return only a JSON object {"terms": [...]} containing 3 to 7 exact
field=value strings from the supplied list. No labels, attack names or speculation."""


def validate_terms(profile, terms):
    if (not isinstance(terms, list) or not 3 <= len(terms) <= 7 or
            not all(isinstance(s, str) and s in profile for s in terms) or
            len(set(terms)) != len(terms)):
        raise ValueError('Expected 3-7 distinct grounded terms from the microcluster profile')
    return terms


def select_terms(profile, model, cache):
    """Optional OpenAI-compatible chat endpoint. Cache by input, prompt and model."""
    endpoint = os.getenv('CGCD_CHAT_URL', 'http://127.0.0.1:11434/v1/chat/completions')
    body = dict(model=model, temperature=0, messages=[
        dict(role='system', content=PROMPT),
        dict(role='user', content=json.dumps(profile, sort_keys=True))])
    digest = sha256((endpoint + json.dumps(body, sort_keys=True)).encode()).hexdigest()
    path = cache / (digest + '.json')
    if path.exists():
        terms = json.loads(path.read_text(encoding='utf8'))['terms']
    else:
        headers = {}
        if os.getenv('CGCD_CHAT_KEY'):
            headers['Authorization'] = 'Bearer ' + os.environ['CGCD_CHAT_KEY']
        response = requests.post(endpoint, json=body, headers=headers, timeout=(5, 90),
                                 allow_redirects=False)
        response.raise_for_status()
        content = response.json()['choices'][0]['message']['content']
        terms = json.loads(content)['terms']
    validate_terms(profile, terms)
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        write(path, dict(terms=terms))
    return terms


def describe(tokens, micro, vocab, model, cache):
    background = np.bincount(tokens.ravel(), minlength=len(vocab)) / len(tokens)
    descriptions = []
    for i in range(int(micro.max())+1):
        subset = tokens[micro == i]
        freq = np.bincount(subset.ravel(), minlength=len(vocab)) / len(subset)
        # One modal value per slot, ranked by enrichment above the candidate pool.
        modes = [max(np.unique(col), key=lambda j: freq[j]) for col in subset.T]
        modes.sort(key=lambda j: freq[j] - background[j], reverse=True)
        profile = {vocab[j]: dict(fraction=round(float(freq[j]), 3),
                                  background=round(float(background[j]), 3)) for j in modes}
        key = sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()
        if isinstance(model, dict):
            if key not in model['terms']:
                raise ValueError(f'Unknown microcluster {key}. Refresh the descriptor file or use --chat-model.')
            terms = validate_terms(profile, model['terms'][key])
        elif model == deepseek.MODEL:
            terms = None
        else:
            terms = select_terms(profile, model, cache) if model else list(profile)[:7]
        descriptions.append(dict(size=len(subset), profile=profile, key=key, terms=terms))
    if model == deepseek.MODEL:
        deepseek.enrich(descriptions,cache)
        for row in descriptions:
            validate_terms(row['profile'],row['terms'])
    return descriptions
