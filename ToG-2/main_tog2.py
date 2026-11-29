import argparse
import os
import time

from llm import LLMClient
from model_trace import ModelTrace
from decisions import decision_connection, parse_stages, question_with_paths, rerank, verdict
from client import QLeverQueryError, QLeverWikidataClient


def parse_bool(value):
    normalized = value.lower()
    if normalized not in {"true", "false"}:
        raise argparse.ArgumentTypeError("expected True or False")
    return normalized == "true"


parser = argparse.ArgumentParser()
parser.add_argument("--decision_stages", type=parse_stages, default=(),
                    help="Comma-separated relation,topic,stop,verdict,rerank or all.")
parser.add_argument("--decision_stop_threshold", type=float, default=0.8)
parser.add_argument("--decision_topic_threshold", type=float, default=0.5)
parser.add_argument("--decision_model", default="typesafe/jev-1.14")
parser.add_argument("--decision-api-base",
                    help="Base URL for Decisions API requests (a trailing /v1 becomes /alpha/decisions). "
                         "Defaults to TOG_DECISIONS_API_BASE, then --api-base.")

parser.add_argument("--dataset", type=str,
                    default="hotpot_e", help="choose the dataset.")
parser.add_argument("--samples", type=int,
                    default=2000, help="choose the number of samples.")
parser.add_argument("--start", type=int,
                    default=0, help="choose the start number of samples.")
parser.add_argument("--max_length", type=int, help="the max length of LLMs output.")
parser.add_argument("--temperature_exploration", type=float,
                    default=0, help="the temperature in exploration stage.")
parser.add_argument("--temperature_reasoning", type=float,
                    default=0, help="the temperature in reasoning stage.")
parser.add_argument("--width", type=int,
                    default=3, help="choose the search width of ToG.")
parser.add_argument("--depth", type=int,
                    default=3, help="choose the search depth of ToG.")
parser.add_argument("--remove_unnecessary_rel", type=bool,
                    default=True, help="whether removing unnecessary relations.")
parser.add_argument("--LLM_type", default="gpt-3.5-turbo", help="Main chat model ID.")
parser.add_argument("--LLM_type_rp", help="Relation pruning model ID. Defaults to the main model.")
parser.add_argument("--api-base", help="Shared chat and Decisions API base. A trailing /v1 becomes /alpha/decisions for decision requests. Overrides TOG_API_BASE.")
parser.add_argument("--api-key", "--opeani_api_keys", dest="api_key", help="Overrides the API key environment variables.")
parser.add_argument("--qlever-endpoint",
                    help="Wikidata QLever SPARQL URL. Overrides TOG_QLEVER_ENDPOINT.")
parser.add_argument("--embedding_model_name", type=str, default="bge-bi")
parser.add_argument("--relation_prune", type=parse_bool, default=True, help="whether to prune the relation")
parser.add_argument("--relation_prune_combination", type=parse_bool, default=True,
                    help="whether to combine the relation prune")
parser.add_argument("--num_sents_for_reasoning", type=int, default=10)
parser.add_argument("--topic_prune", type=parse_bool, default=True)
parser.add_argument("--gpt_only", type=parse_bool, default=False)
parser.add_argument("--self_consistency", type=parse_bool, default=True)
parser.add_argument("--self_consistency_threshold", type=float, default=0.8)
parser.add_argument("--clue_query", type=bool, default=True)
def sliding_window_type(s):
    try:
        window_size, step_size = map(int, s.split(','))
        return window_size, step_size
    except:
        raise argparse.ArgumentTypeError("Sliding window must be two integers separated by a comma, e.g., 3,2")

parser.add_argument(
    'sliding_window',
    type=sliding_window_type,
    help='Specify sliding window size and step size as two integers separated by a comma, e.g., 3,2',
    nargs='?',
    default=(1, 1)
)

parser.add_argument("--output", help="File for self-consistency data.")
parser.add_argument("--verbose", metavar="LOG_DIR",
                    help="Save model call JSON files in a new run folder under LOG_DIR.")
args = parser.parse_args()
if not all(0 <= threshold <= 1 for threshold in (args.decision_stop_threshold, args.decision_topic_threshold)):
    parser.error("Decision thresholds must lie between 0 and 1.")
if args.decision_stages:
    try:
        decision_base = args.decision_api_base or os.getenv("TOG_DECISIONS_API_BASE") or args.api_base
        args.decision_endpoint, args.decision_api_key = decision_connection(decision_base, args.api_key)
    except ValueError as error:
        parser.error(str(error))
wiki_client = None
if not args.gpt_only:
    endpoint = args.qlever_endpoint
    if endpoint is None:
        endpoint = os.getenv("TOG_QLEVER_ENDPOINT")
    try:
        wiki_client = QLeverWikidataClient(endpoint)
        wiki_client.test_connection()
    except (ValueError, QLeverQueryError) as error:
        parser.error(str(error))

if args.output is None:
    args.output = f"{args.dataset}_self_consistency"
if args.LLM_type_rp is None:
    args.LLM_type_rp = args.LLM_type
try:
    args.trace = ModelTrace(args.verbose) if args.verbose is not None else None
    if args.trace:
        print(f"Model call logs: {args.trace.directory}", flush=True)
    args.llm = LLMClient((args.LLM_type, args.LLM_type_rp), args.api_base, args.api_key, trace=args.trace)
except ValueError as error:
    parser.error(str(error))

from utils import *
from search import *
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
from wiki_func import *

start = args.start
datas, question_string = prepare_dataset(args.dataset)

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
print(f"Available GPU IDs: {os.environ['CUDA_VISIBLE_DEVICES']}")

if args.embedding_model_name == "bge-bi":
    from FlagEmbedding import FlagModel
    print('loading rank model bge embedding model...')
    emb_model = FlagModel('BAAI/bge-large-en-v1.5', use_fp16=False)
elif args.embedding_model_name == "minilm":
    from sentence_transformers import CrossEncoder
    print('loading rank model minilm...')
    emb_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', max_length=512)
elif args.embedding_model_name == "bm25":
    print('loading rank model bm25...')
    emb_model = compute_bm25_similarity
elif args.embedding_model_name == 'bge-ce':
    from FlagEmbedding import FlagReranker
    print("loading rank model bge reranker...")
    emb_model = FlagReranker('BAAI/bge-reranker-large', use_fp16=False)
elif args.embedding_model_name == 'colbert':
    from FlagEmbedding import BGEM3FlagModel
    print("loading rank model Colbert...")
    emb_model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)

samples_length = args.samples

print("Start Running ToG on %s dataset." % args.dataset)

print('Dataset length: ' + str(len(datas)))

print('Test samples length: ' + str(samples_length))

def main_wiki_new(original_question, topic_entity, ground_truth, data_point):
    clue = ''
    question = original_question
    hops = []
    model_state = question_with_paths(question, hops)
    print('\n')
    print('Question   ' + question)
    print('topic_entity   ' + str(','.join(topic_entity)))
    print('\n')
    cluster_chain_of_entities = []
    search_entity_list = []
    Total_Related_Senteces = []

    if args.self_consistency:
        if data_point["cot_sc_score"] >= args.self_consistency_threshold:
            return data_point["cot_sc_response"], search_entity_list, [], [], 'gpt self-consistency', ''

    if len(topic_entity) == 0 or args.gpt_only:
        answer = generate_only_with_gpt(model_state, args)
        endmode = 'generate_without_explored_paths'
        remark = 'no_topic_entity'
        print(remark)
        return answer, search_entity_list, [], [], endmode, remark

    if args.topic_prune and len(topic_entity) > 2:

        print('--------------- topic entity prune ---------------')
        topic_entity = topic_e_prune(model_state, topic_entity, args)

        if len(topic_entity) == 0:
            answer = generate_only_with_gpt(model_state, args)
            endmode = 'generate_without_explored_paths.'
            remark = 'no_topic_entity_tp'
            print(remark)
            return answer, search_entity_list, [], [], endmode, remark
    else:
        print("No topic prune.")


    print('---------------collecting topic_entity docs---------------')
    wiki_client.prefetch([{'name': topic_entity[e], 'id': e} for e in topic_entity if e != "[FINISH_ID]"])
    for entity_id in topic_entity:
        if entity_id != "[FINISH_ID]":
            entity_name = topic_entity[entity_id]
            related_passage = get_wikipedia_page(wiki_client, {'name': entity_name, 'id': entity_id})
            paragraph, sorted_sentences = pages_embedding_search(question, related_passage, args,
                                                                 emb_model, top_k=3)
            Total_Related_Senteces.extend(sorted_sentences)


    if args.depth == 0:
        if 'rerank' in args.decision_stages:
            Total_Related_Senteces = rerank(model_state, Total_Related_Senteces, 'text', 2 * args.num_sents_for_reasoning, args)
        references = ''
        if len(Total_Related_Senteces) > 0:
            references += "# References \n"
            for idx, s in enumerate(Total_Related_Senteces[:args.num_sents_for_reasoning]):
                references += s["text"].strip() + '\n'
        if 'fever' in args.dataset or 'creak' in args.dataset:
            check_prompt = '### Claim:' + model_state
            if "fever" in args.dataset:
                system_prompt = prompt_reasoning_fever_3shot_2
            else:
                system_prompt = prompt_reasoning_creak_3shot
        else:
            check_prompt = '### Question:' + model_state
            system_prompt = vanilla_prompt_reasoning_qa_2shot
        final_prompt = system_prompt + '\n' + check_prompt + '\n' + references + '\n'
        if 'verdict' in args.decision_stages and 'fever' in args.dataset:
            label = verdict(check_prompt + '\n' + references, args)
            if label:
                return '{' + label + '}', [], Total_Related_Senteces, [], 'verdict', ''
        answer = args.llm.complete(final_prompt, 0, 512, args.LLM_type)
        return answer, [], [], [], '', ''

    pre_relations = [''] * len(topic_entity)
    pre_heads = [-1] * len(topic_entity)

    for depth in range(1, args.depth + 1):
        print('\n-----------------------depth: ' + str(depth) + '-----------------------')
        current_entity_relations_list = []
        all_entity_relations = {}

        for index, entity_id in enumerate(topic_entity):
            if entity_id != "[FINISH_ID]":
                if args.relation_prune:
                    if args.relation_prune_combination:
                        retrieve_relations = relation_search(entity_id, topic_entity[entity_id], pre_relations[index],
                                                             pre_heads[index], question, args, wiki_client)
                        all_entity_relations[entity_id] = retrieve_relations
                    else:
                        retrieve_relations_with_scores = relation_search_prune(entity_id, topic_entity[entity_id],
                                                                               pre_relations[index], pre_heads[index],
                                                                               model_state, args,
                                                                               wiki_client)
                        for relation in retrieve_relations_with_scores:
                            relation['entity_id'] = entity_id
                            relation['entity_name'] = topic_entity[entity_id]
                        current_entity_relations_list.extend(retrieve_relations_with_scores)
                else:
                    retrieve_relations = relation_search(entity_id, topic_entity[entity_id], pre_relations[index],
                                                         pre_heads[index], question, args, wiki_client)

                    print(len(retrieve_relations))
                    current_entity_relations_list.extend(retrieve_relations)

        if args.relation_prune_combination and args.relation_prune:
            current_entity_relations_list.extend(
                relation_prune_all(all_entity_relations, model_state, args))

        print(
            '\n---------------Find relation for: {}.---------------'.format(
                ','.join(topic_entity)))
        print('---------------total ' + str(len(current_entity_relations_list)) + ' rels')
        print(current_entity_relations_list)
        print('\n')

        if depth == 1 and len(current_entity_relations_list) == 0:
            answer = generate_only_with_gpt(model_state, args)
            remark = 'WiKi Error: cant find relation of first topic_entity. Depth 1 '
            print(remark, ": ", question)
            end_mode = 'generate_only_with_gpt'

            return answer, search_entity_list, Total_Related_Senteces, [], end_mode, remark

        Indepth_total_candidates = []
        each_relation_right_entityList = []
        for relation in current_entity_relations_list:
            print('\n-------------------------------Searching ' + str(relation['entity_name']) + 'relation:  ' + str(
                relation['relation']))
            if relation['head']:
                entity_candidates = entity_search(relation['entity_id'], relation['relation'], wiki_client, True)
            else:
                entity_candidates = entity_search(relation['entity_id'], relation['relation'], wiki_client, False)
            if len(entity_candidates) == 0:
                continue

            print('\n---------------Collected entity_candidates---------------')
            print(entity_candidates)

            entity_candidates = [candidate for candidate in entity_candidates if len(candidate['name']) > 2]
            print('\n---------------Collecting entity_candidates docs---------------')
            wiki_client.prefetch([candidate for candidate in entity_candidates if candidate['id'] != '[FINISH_ID]'])
            for candidate in entity_candidates:
                if candidate['id'] != '[FINISH_ID]':
                    related_passage = get_wikipedia_page(wiki_client, candidate)
                    paragraphs = pages_embedding_search_only_para(related_passage)
                    candidate['related_paragraphs'] = paragraphs
                else:
                    candidate['related_paragraphs'] = []

            entity_candidates = [candidate for candidate in entity_candidates if
                                 bool(candidate.get('related_paragraphs'))]
            Indepth_total_candidates = update_history_find_entity(entity_candidates, relation, Indepth_total_candidates)
            each_relation_right_entityList.append({'current_relation': relation, 'right_entity': entity_candidates})

        search_entity_list.append({'depth': depth, 'current_entity_relations_list': current_entity_relations_list,
                                   'each_relation_right_entityList': each_relation_right_entityList})

        if len(Indepth_total_candidates) == 0:
            if depth:
                answer = generate_only_with_gpt(model_state, args)
                remark = 'no entity find in depth{}'.format(depth)
                end_mode = 'generate_only_with_gpt'
                print(remark)
                return answer, search_entity_list, Total_Related_Senteces, [], end_mode, remark

        flag, chain_of_entities, entities_id, pre_relations, pre_heads, sorted_entity_list, Indepth_total_candidates = para_rank_topk(
            question, Indepth_total_candidates, args, emb_model, model_state=model_state)

        cluster_chain_of_entities.append(chain_of_entities)

        if flag:
            hops.append([{
                'from': [entity['topic_entity_id'], entity['topic_entities']],
                'relation': entity['relation'],
                'direction': 'outgoing' if entity['head'] else 'incoming',
                'to': [entity['id'], entity['name']],
            } for entity in sorted_entity_list])
            model_state = question_with_paths(question, hops)
            for entity in sorted_entity_list:
                s = entity['sentences']
                Total_Related_Senteces.extend(s)
            Total_Related_Senteces = list({sentence['text']: sentence for sentence in Total_Related_Senteces}.values())
            sents = [s['text'] for s in Total_Related_Senteces]
            scores = s2p_relevance_scores(sents, question, args, emb_model)
            Total_Related_Senteces = scores_rank(scores, sents)
            if 'rerank' in args.decision_stages:
                Total_Related_Senteces = rerank(model_state, Total_Related_Senteces, 'text', 2 * args.num_sents_for_reasoning, args)
            stop, answer, kg_prompt = reasoning(model_state, Indepth_total_candidates, Total_Related_Senteces,
                                                args, clue,
                                                final_hop=depth == args.depth or if_finish_list(list(entities_id))[0])
            if stop:
                print("\n-----------------------Find answer. ToG stoped at depth %d." % depth)
                end_mode = 'reasoning stop'
                remark = "Find answer. ToG stoped at depth %d." % depth

                return answer, search_entity_list, Total_Related_Senteces, cluster_chain_of_entities, end_mode, remark
            else:
                print("\n-----------------------depth %d still not find the answer." % depth)
                flag_finish, entities_id = if_finish_list(entities_id)

                if flag_finish:
                    answer = generate_only_with_gpt(model_state, args)
                    remark = "After entity_find_prune, all entities_id == [FINISH_ID]. No new knowledge added during search depth %d, stop searching." % depth

                    end_mode = 'generate_only_with_gpt'
                    print(remark)
                    return answer, search_entity_list, Total_Related_Senteces, [], end_mode, remark
                else:
                    topic_entity = wiki_client.entity_labels(entities_id)
                    continue
        else:
            remark = 'Last situation topic entity rank list in empty in depth {}, generate_only_with llm.'.format(depth)
            end_mode = 'generate_only_with_gpt'
            print(remark)
            if 'fever' in args.dataset:
                answer = 'The answer is {NOT ENOUGH INFO}.'
            else:
                answer = generate_only_with_gpt(model_state, args)
            return answer, search_entity_list, Total_Related_Senteces, [], end_mode, remark

    answer = generate_only_with_gpt(model_state, args)
    remark = 'Last situation.Not into depth. whether it trigger'
    end_mode = 'generate_only_with_gpt'
    print(remark)
    return answer, search_entity_list, Total_Related_Senteces, [], end_mode, remark

length = min(samples_length, len(datas))


for i in range(start, length):
    data = datas[i]
    query = data[question_string]
    if args.self_consistency:
        data_point = self_consistency(question_with_paths(query, []), data, i, args)
    else:
        data_point = []
    if 'qid_topic_entity' in data:
        topic_entity = data['qid_topic_entity']
    else:
        topic_entity = data['entities']
    if 'answer' in data:
        ground_truth = data["answer"]
    elif 'answers' in data:
        ground_truth = data["answers"]
    elif 'fever' in args.dataset:
        ground_truth = data['label']
    else:
        ground_truth = ''

    question_started = time.monotonic()
    answer, search_entity_list, Total_Related_Senteces, cluster_chain_of_entities, end_mode, remark = main_wiki_new(
        query, topic_entity, ground_truth, data_point)
    question_elapsed = time.monotonic() - question_started

    save_2_jsonl_simplier(query, ground_truth, answer, search_entity_list, Total_Related_Senteces,
                          cluster_chain_of_entities, args.dataset, end_mode, remark, args, question_elapsed)

