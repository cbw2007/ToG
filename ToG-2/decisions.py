import json
import os
import time
from urllib.parse import urlsplit

import requests

STAGES = ('relation', 'topic', 'stop', 'verdict', 'rerank')


def question_with_paths(question, hops):
    """Each inner list holds the selected traversal edges for one completed hop."""
    return question + '\n### Traversed paths:\n' + json.dumps(hops, ensure_ascii=False)


def decision_connection(api_base, api_key):
    configured = api_base or os.getenv('TOG_API_BASE')
    base = (configured or 'https://openrouter.ai/api/v1').strip().rstrip('/')
    url = urlsplit(base)
    port = url.port
    if (url.scheme not in ('http', 'https') or not url.hostname or
            url.username is not None or url.query or url.fragment):
        raise ValueError('Invalid Decisions API base URL.')
    prefix = url.path.removesuffix('/v1')
    endpoint = url._replace(path=prefix + '/alpha/decisions').geturl()
    # Without a shared base, chat and decisions may use different providers.
    key = (api_key or os.getenv('TOG_API_KEY')) if configured else None
    if not key and url.scheme == 'https' and url.hostname == 'openrouter.ai' and port in (None, 443):
        key = os.getenv('OPENROUTER_API_KEY')
    if not key or not key.strip():
        raise ValueError('Missing Decisions API key. For a shared base set --api-key or TOG_API_KEY; '
                         'for OpenRouter set OPENROUTER_API_KEY.')
    return endpoint, key.strip()


def parse_stages(value):
    names = set(value.split(','))
    if names == {'all'}:
        return STAGES
    if names.difference(STAGES):
        raise ValueError('unknown decision stage')
    return tuple(name for name in STAGES if name in names)


def decide(stage, state, questions, args):
    values = {}
    items = list(questions.items())
    for start in range(0, len(items), 16):
        batch = dict(items[start:start + 16])
        started = time.monotonic()
        request = {'model': args.decision_model, 'state': state, 'questions': batch}
        trace = getattr(args, 'trace', None)
        payload = None
        response = None
        try:
            response = requests.post(
                args.decision_endpoint,
                headers={'Authorization': 'Bearer ' + args.decision_api_key},
                json=request,
                timeout=float(os.getenv('TOG_DECISION_TIMEOUT', '45')),
            )
            response.raise_for_status()
            payload = response.json()
            for key, spec in batch.items():
                kind = spec['type']
                answer = payload['answers'][key]
                value = answer[kind]
                if answer['type'] != kind:
                    raise ValueError('incorrect decision type')
                if kind == 'choice':
                    valid = value in spec['criteria']
                else:
                    maximum = 1 if kind == 'noul' else len(spec['criteria']) - 1
                    valid = type(value) in (int, float) and 0 <= value <= maximum
                if not valid:
                    raise ValueError('invalid decision value')
                values[key] = value
            print(json.dumps({'stage': stage, 'model': payload.get('model', args.decision_model),
                              'values': {key: values[key] for key in batch}, 'usage': payload.get('usage'),
                              'elapsed_s': time.monotonic() - started}))
        except (requests.RequestException, ValueError, TypeError, KeyError) as error:
            if trace:
                trace.record("decision", started, request, stage=stage, response=payload,
                             http_status=response.status_code if response is not None else None,
                             error=type(error).__name__, fallback=True)
            print(f'{stage} decision fallback ({len(items)} questions): {error}')
            return None
        if trace:
            trace.record("decision", started, request, stage=stage, response=payload, fallback=False)
    return values


def rerank(question, rows, field, limit, args):
    shortlist = rows[:limit]
    questions = {f'p{i}': {'type': 'score', 'instructions': 'Rate the evidence this passage provides '
                           'for the question: ' + row[field],
                           'criteria': ['Irrelevant', 'Intermediate clue', 'Direct evidence']}
                 for i, row in enumerate(shortlist)}
    scores = decide('rerank', question, questions, args)
    if scores is None:
        return rows
    ranked = [dict(row, score=scores[f'p{i}'] / 2) for i, row in enumerate(shortlist)]
    return sorted(ranked, key=lambda row: -row['score']) + rows[limit:]


def verdict(state, args):
    labels = {'SUPPORTS': 'Evidence establishes the claim', 'REFUTES': 'Evidence contradicts the claim',
              'NOT ENOUGH INFO': 'Evidence is insufficient to decide'}
    result = decide('verdict', state, {'label': {'type': 'choice', 'criteria': labels,
                    'instructions': 'Classify the claim using only the supplied evidence.'}}, args)
    return result['label'] if result else None


def rank_relations(question, candidates, args):
    """Return selected graph edges, or None to use the chat pruner."""
    questions = {}
    for i, edge in enumerate(candidates):
        entity = f"{edge['entity_name']} ({edge['entity_id']})"
        subject, obj = (entity, '?') if edge['head'] else ('?', entity)
        questions[f'r{i}'] = {
            'type': 'score',
            'instructions': f"How useful is exploring ({subject}, {edge['relation']}, {obj}) for answering the question?",
            'criteria': ['Unrelated', 'May reveal an intermediate clue', 'Directly advances the answer'],
        }
    scores = decide('relation', question, questions, args)
    if scores is None:
        return None
    ranked = [dict(edge, score=scores[f'r{i}'] / 2) for i, edge in enumerate(candidates)]
    ranked.sort(key=lambda edge: (-edge['score'], edge['entity_id'], edge['relation'], edge['head']))
    return [edge for edge in ranked if edge['score'] >= 0.2][:args.width]
