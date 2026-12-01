"""Read-only Hotpot graph/corpus/index audit with local embedding probes."""
import json
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pymysql
import requests
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_hotpotqa_cape_cta_ebc_20260907 import DEFAULT_OUT, load, put, sha
from scripts.sag2_cape_exact_document_adapter import normalize_chunk

SOURCE = 'hotpotqa-20260709_175108'


def jsonl(path, rows):
    with path.open('x', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
    return sha(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-name', default='003_graph_snapshot_v3')
    args = parser.parse_args()
    out = DEFAULT_OUT / args.output_name
    if out.exists():
        raise FileExistsError(out)
    d = dotenv_values(ROOT / '.env')
    conn = pymysql.connect(host=d['MYSQL_HOST'], port=int(d['MYSQL_PORT']), user=d['MYSQL_USER'],
        password=d['MYSQL_PASSWORD'], database=d['MYSQL_DATABASE'], charset='utf8mb4',
        connect_timeout=10, read_timeout=60)
    try:
        with conn.cursor() as c:
            c.execute('SELECT id,name FROM source_config WHERE id=%s', (SOURCE,))
            source = c.fetchone()
            assert source and source[0] == SOURCE
            c.execute('SELECT id,heading,content FROM source_chunk WHERE source_config_id=%s ORDER BY id', (SOURCE,))
            chunks = [{'chunk_id': str(a), 'title': str(b or ''), 'text': normalize_chunk(str(b or ''), str(v or '')).strip()}
                      for a, b, v in c.fetchall()]
            c.execute('SELECT se.id,se.chunk_id,sc.heading,sc.content,se.content FROM source_event se JOIN source_chunk sc ON sc.id=se.chunk_id WHERE se.source_config_id=%s ORDER BY se.id', (SOURCE,))
            events = [{'event_id': str(a), 'chunk_id': str(b), 'title': str(t or ''),
                       'text': normalize_chunk(str(t or ''), str(v or '')).strip(), 'event_content': str(ec or '')}
                      for a,b,t,v,ec in c.fetchall()]
            c.execute('SELECT ee.event_id,ee.entity_id,e.normalized_name,e.name,e.type FROM event_entity ee JOIN source_event se ON se.id=ee.event_id JOIN entity e ON e.id=ee.entity_id WHERE se.source_config_id=%s ORDER BY ee.event_id,ee.entity_id', (SOURCE,))
            relations = [{'event_id':str(a), 'entity_id':str(b), 'normalized_name':str(n or ''), 'name':str(v or ''), 'type':str(t or '')}
                         for a,b,n,v,t in c.fetchall()]
            c.execute('SELECT COUNT(*) FROM entity WHERE source_config_id=%s', (SOURCE,))
            entity_count = c.fetchone()[0]
    finally:
        conn.close()
    corpus = load(ROOT / 'pipeline/evaluation/dataset/hotpotqa_corpus.json')
    def canonical(r):
        return r['title'], ' '.join(r['text'].split())
    exact = Counter(map(canonical, chunks)) == Counter(map(canonical, corpus))
    checks = {'corpus_multiset_matches': exact, 'chunks_9811': len(chunks) == 9811,
              'events_9811': len(events) == 9811,
              'one_event_per_chunk': Counter(e['chunk_id'] for e in events) == Counter(c['chunk_id'] for c in chunks)}
    session = requests.Session()
    session.trust_env = False
    probes = []
    counts = {}
    mappings = {}
    for index, id_field, pairs, expected in [
        ('source_chunks', 'chunk_id', [('heading','heading_vector'), ('content','content_vector')], len(chunks)),
        ('event_vectors', 'event_id', [('title','title_vector'), ('content','content_vector')], len(events)),
        ('entity_vectors', 'entity_id', [('name','vector')], entity_count),
        ('event_entity_vectors', 'event_id', [('description','vector')], len(relations))]:
        base = 'http://127.0.0.1:9200/' + index
        query = {'bool': {'filter': [{'term': {'source_config_id': SOURCE}}], 'must_not': [{'term': {'is_delete': True}}]}}
        response = session.post(base + '/_count', json={'query': query}, timeout=20)
        response.raise_for_status()
        counts[index] = response.json()['count']
        checks[index + '_count_matches_sql'] = counts[index] == expected
        response = session.get(base + '/_mapping', timeout=20)
        response.raise_for_status()
        mappings[index] = response.json()[index]['mappings']
        response = session.post(base + '/_search', json={'size': 5, 'query': query, 'sort': [{id_field: 'asc'}]}, timeout=30)
        response.raise_for_status()
        docs = [h['_source'] for h in response.json()['hits']['hits']]
        for field, vector_field in pairs:
            if field == 'content':
                title_field = 'heading' if index == 'source_chunks' else 'title'
                limit = 1024 if index == 'source_chunks' else 500
                texts = [f"{doc[title_field]}\n\n{doc[field][:limit]}" for doc in docs]
            else:
                texts = [str(doc[field]) for doc in docs]
            response = session.post('http://127.0.0.1:9011/v1/embeddings', json={'model':'BAAI/bge-large-en-v1.5','input':texts}, timeout=180)
            response.raise_for_status()
            fresh = response.json()['data']
            for doc, new in zip(docs, fresh):
                a, b = np.asarray(doc[vector_field]), np.asarray(new['embedding'])
                cosine = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
                probes.append({'index':index, 'id':doc.get('id'), 'field':field, 'dims':len(a), 'cosine':cosine})
    checks['embedding_probe_agreement'] = all(p['dims'] == 1024 and p['cosine'] >= .9999 for p in probes)
    out.mkdir()
    artifacts = {'events.jsonl': jsonl(out/'events.jsonl', events),
                 'event_entities.jsonl': jsonl(out/'event_entities.jsonl', relations),
                 'chunks.jsonl': jsonl(out/'chunks.jsonl', chunks)}
    report = {'source_config_id':SOURCE, 'status':'PASS' if all(checks.values()) else 'FAIL',
        'checks':checks, 'sql_counts':{'chunks':len(chunks),'events':len(events),'event_entities':len(relations),'entities':entity_count},
        'es_counts':counts, 'embedding_probes':probes, 'es_mappings':mappings,
        'embedding_model':'BAAI/bge-large-en-v1.5',
        'content_vector_recipe':'chunks: heading + two newlines + content[:1024]; events: title + two newlines + content[:500], from loader.py and saver.py/ExtractConfig',
        'embedding_verification_scope':'30 deterministic text/vector pairs across four indexes; not an exhaustive vector identity proof',
        'local_model_config_sha256':sha(ROOT/'modelscope_cache/models/Xorbits--bge-large-en-v1.5/snapshots/master/config.json'),
        'corpus_sha256':sha(ROOT/'pipeline/evaluation/dataset/hotpotqa_corpus.json'),
        'artifacts':artifacts, 'script_sha256':sha(__file__), 'provider_calls':0,
        'manual_repairs':'Preserved existing index; see hashed extraction issue log. No new manual repairs.'}
    put(out/'snapshot_audit.json',report)
    print(json.dumps({k:report[k] for k in ['status','checks','sql_counts','es_counts']}))
    if not all(checks.values()):
        raise RuntimeError('Snapshot compatibility failed; inspect audit before launching retrieval')


if __name__ == '__main__':
    main()
