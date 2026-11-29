import io
import json
import runpy
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import decisions
import utils
import wiki_func


class TraversedPathsTest(unittest.TestCase):
    def setUp(self):
        output = redirect_stdout(io.StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)
        argv = ['main', '--gpt_only', 'True', '--embedding_model_name', 'bm25',
                '--samples', '0', '--self_consistency', 'False']
        with (patch.object(sys, 'argv', argv), patch('llm.LLMClient'),
              patch.object(utils, 'prepare_dataset', return_value=([], 'q'))):
            main = runpy.run_path(str(Path(__file__).with_name('main_tog2.py')))
        self.run_search = main['main_wiki_new']
        env = self.run_search.__globals__
        self.args = env['args']
        self.args.gpt_only = False
        self.args.width = self.args.depth = 2
        self.args.decision_stages = decisions.STAGES
        self.args.decision_endpoint = 'mock'
        self.args.decision_api_key = 'mock'
        self.requests = []
        self.chat = []
        self.fail = False

        def post(url, *, headers, json, timeout):
            spec = json['questions']
            key = next(iter(spec))
            kind = spec[key]['type']
            self.requests.append((key, self.paths(json['state'])))
            if self.fail:
                raise ValueError('offline fallback')
            value = {'choice': 'SUPPORTS', 'score': 2, 'noul': 1}[kind]
            if key == 'ready':
                value = int(len(self.requests[-1][1]) == 2)
            answers = {k: {'type': kind, kind: value if k not in ('Q8', 'Q9') else 0} for k in spec}
            response = Mock()
            response.json.return_value = {'answers': answers}
            return response

        def complete(prompt, *args):
            self.chat.append(self.paths(prompt))
            return 'The answer is {yes}.'

        self.args.llm.complete.side_effect = complete
        def complete_json(prompt, *args):
            self.chat.append(self.paths(prompt))
            return '{"Q1":"Root"}'
        self.args.llm.complete_json.side_effect = complete_json
        http = patch.object(decisions.requests, 'post', side_effect=post)
        http.start()
        self.addCleanup(http.stop)
        tokenizer = patch('tiktoken.encoding_for_model', return_value=Mock(encode=str.split))
        tokenizer.start()
        self.addCleanup(tokenizer.stop)
        graph = Mock()
        graph.entity_labels.side_effect = lambda ids: dict.fromkeys(ids, 'Twin')
        graph.relations.side_effect = lambda eid: {'head': [{'label': 'link'}], 'tail': []}
        def edges(eid, name, *args):
            return [dict(entity_id=eid, entity_name=name, relation='link', head=eid != 'Q2')]
        def neighbors(eid, *args):
            ids = {'Q1': ['Q2', 'Q3', 'Q4'], 'Q2': ['Q5'], 'Q3': ['Q6']}[eid]
            return [dict(id=i, name='Twin' if i != 'Q4' else 'Pruned') for i in ids]
        def scores(texts, query, *args):
            self.assertNotIn('Traversed paths', query)
            return [0 if t == 'Q4' else 1 for t in texts]
        env.update(wiki_client=graph, relation_search=edges, entity_search=neighbors,
                   get_wikipedia_page=lambda client, e: e['id'],
                   pages_embedding_search=lambda *a, **kw: ('', [{'text': 'reference'}]),
                   pages_embedding_search_only_para=lambda page: [page], s2p_relevance_scores=scores)
        scoring = patch.multiple(wiki_func, s2p_relevance_scores=scores,
                                 split_sentences_windows=lambda text, *args: [text])
        scoring.start()
        self.addCleanup(scoring.stop)
        self.roots = {'Q1': 'Root', 'Q8': 'Unused A', 'Q9': 'Unused B'}

    def paths(self, prompt):
        marker = '### Traversed paths:\n'
        self.assertEqual(prompt.count(marker), 1)
        return json.JSONDecoder().raw_decode(prompt.split(marker)[1])[0]

    def test_two_hops_and_next_question(self):
        # Scores for the paragraph shortlist preserve local ordering.
        self.run_search('First?', self.roots, '', {})
        self.assertEqual([(key, len(hops)) for key, hops in self.requests],
                         [('Q1', 0), ('r0', 0), ('p0', 0), ('p0', 1), ('ready', 1),
                          ('r0', 1), ('p0', 1), ('p0', 2), ('ready', 2)])
        history = self.requests[-1][1]
        self.assertEqual(self.chat, [history])
        self.assertEqual(self.requests[3][1], history[:1])
        self.assertEqual({tuple(e['to']) for e in history[0]}, {('Q2', 'Twin'), ('Q3', 'Twin')})
        self.assertEqual({(e['from'][0], e['direction'], e['to'][0]) for e in history[1]},
                         {('Q2', 'incoming', 'Q5'), ('Q3', 'outgoing', 'Q6')})
        self.args.depth = 0
        self.args.dataset = 'fever'
        self.requests.clear()
        self.run_search('Second?', self.roots, '', {})
        self.assertEqual(self.requests, [('Q1', []), ('p0', []), ('label', [])])

    def test_direct_and_fallback_prompts(self):
        self.fail = True
        state = decisions.question_with_paths('Question?', [[{'relation': 'link'}]])
        edge = dict(entity_id='Q2', entity_name='Twin', head=True, relation='link')
        for stages in (decisions.STAGES, ()):
            self.args.decision_stages = stages
            self.args.dataset = 'fever'
            self.args.depth = 0
            self.run_search('Zero?', self.roots, '', {})
            self.assertEqual(self.chat[-2:], [[], []])
            wiki_func.relation_prune_all({'Q2': [edge]}, state, self.args)
            wiki_func.relation_search_prune('Q2', 'Twin', '', True, state, self.args,
                                            self.run_search.__globals__['wiki_client'])
            wiki_func.reasoning(state, [], [], self.args, 'clue')
            self.args.dataset = 'hotpot_e'
            wiki_func.reasoning(state, [], [], self.args, 'clue')
            self.assertEqual(self.chat[-4:], [self.paths(state)] * 4)
            if stages:
                self.assertEqual(self.requests[-4:], [(key, self.paths(state))
                                                      for key in ('r0', 'r0', 'label', 'ready')])
