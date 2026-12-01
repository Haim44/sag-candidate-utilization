"""Freeze question-only grouped splits and audit Hotpot assets; no provider calls."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / 'output/audits/hotpotqa_cape_cta_ebc_20260907'
OLD = ROOT / 'output/audits/sag2_rccr_per_3day_20260826'
SEED = 'hotpotqa-cape-cta-ebc-grouped-v1-20260907'
COUNTS = {'bridge': {'train': 487, 'validation': 162, 'test': 162},
          'comparison': {'train': 113, 'validation': 38, 'test': 38}}


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode()
    with path.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return hashlib.sha256(data).hexdigest()


def normalized(question):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', question).casefold()))


def grouped_questions(rows):
    """Conservative lexical grouping, deliberately not a semantic-dedup claim."""
    texts = [normalized(r['question']) for r in rows]
    vectors = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), lowercase=False).fit_transform(texts)
    similarities = (vectors @ vectors.T).tocoo()
    parents = list(range(len(rows)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    edges, review = [], []
    for i, j, value in zip(similarities.row, similarities.col, similarities.data):
        if i >= j or value < 0.80:
            continue
        a, b = set(texts[i].split()), set(texts[j].split())
        jac = len(a & b) / max(1, len(a | b))
        group = texts[i] == texts[j] or value >= 0.90 or jac >= 0.85
        pair = {'left_id': rows[i]['_id'], 'right_id': rows[j]['_id'],
                'left_question': rows[i]['question'], 'right_question': rows[j]['question'],
                'char_tfidf_cosine': float(value), 'token_jaccard': jac,
                'grouped': bool(group)}
        review.append(pair)
        if group:
            parents[find(j)] = find(i)
            edges.append(pair)
    # Token Jaccard rule also applies when character cosine is below 0.80.
    tokens = [set(t.split()) for t in texts]
    existing = {(p['left_id'], p['right_id']) for p in review}
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if (rows[i]['_id'], rows[j]['_id']) in existing:
                continue
            jac = len(tokens[i] & tokens[j]) / max(1, len(tokens[i] | tokens[j]))
            if jac >= 0.85 or texts[i] == texts[j]:
                parents[find(j)] = find(i)
                pair = {'left_id': rows[i]['_id'], 'right_id': rows[j]['_id'],
                        'left_question': rows[i]['question'], 'right_question': rows[j]['question'],
                        'token_jaccard': jac, 'grouped': True}
                review.append(pair)
                edges.append(pair)
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[find(i)].append(i)
    return list(groups.values()), {'normalization': 'NFKC/casefold/word tokens',
        'group_rule': 'exact normalized OR char_wb TFIDF(3,5) cosine >= .90 OR token Jaccard >= .85',
        'review_rule': 'char cosine >= .80 plus all grouped edges',
        'uses_answers_or_supporting_facts': False,
        'limitation': 'Lexical screen only; does not establish absence of semantic duplicates.',
        'exact_duplicate_groups': sum(v > 1 for v in Counter(texts).values()),
        'groups': len(groups), 'grouped_edges': edges, 'review_pairs': review}


def take_groups(groups, count):
    reachable = {0: ()}
    for k, g in enumerate(groups):
        for subtotal, chosen in list(reachable.items()):
            total = subtotal + len(g)
            if total <= count and total not in reachable:
                reachable[total] = chosen + (k,)
        if count in reachable:
            selected = set(reachable[count])
            return [g for k, g in enumerate(groups) if k in selected], [g for k, g in enumerate(groups) if k not in selected]
    raise ValueError(f'No group-preserving exact allocation for {count}')


def split_members(rows, groups):
    splits = {name: [] for name in ('train', 'validation', 'test')}
    group_ids = {}
    for g in groups:
        gid = hashlib.sha256('|'.join(sorted(rows[i]['_id'] for i in g)).encode()).hexdigest()
        for i in g:
            group_ids[i] = gid
        if len({rows[i]['type'] for i in g}) != 1:
            raise ValueError('Mixed-type near-duplicate group requires explicit allocation adjustment')
    for kind, targets in COUNTS.items():
        remaining = [g for g in groups if rows[g[0]]['type'] == kind]
        remaining.sort(key=lambda g: hashlib.sha256(f'{SEED}|{kind}|{group_ids[g[0]]}'.encode()).hexdigest())
        for name, count in targets.items():
            chosen, remaining = take_groups(remaining, count)
            splits[name].extend(i for g in chosen for i in g)
        assert not remaining
    result = {}
    for name, indices in splits.items():
        indices.sort(key=lambda i: hashlib.sha256(f'{SEED}|order|{rows[i]["_id"]}'.encode()).hexdigest())
        result[name] = [{'question_index': k + 1, 'canonical_question_index': i + 1,
                         'sample_id': rows[i]['_id'], 'question': rows[i]['question'],
                         'type': rows[i]['type'], 'group_id': group_ids[i]} for k, i in enumerate(indices)]
    smoke = []
    for kind, n in [('bridge', 16), ('comparison', 4)]:
        smoke.extend([r for r in result['train'] if r['type'] == kind][:n])
    result['train20'] = [dict(r, question_index=i + 1) for i, r in enumerate(smoke)]
    return result


def audit_stage(rows):
    by_id = {r['_id']: r for r in rows}
    report = {'status': 'QUARANTINED_PENDING_INDEX_EMBEDDING_PROMPT_PROVENANCE', 'trajectories': []}
    for trajectory in (1, 2, 3):
        base = OLD / f'03_hotpot_stage200/retrieval/trajectory_{trajectory}'
        path = base / 'search_results.merged.json'
        data = load(path)
        records = data['records']
        issues, fields, canonical_ids = [], Counter(), []
        for r in records:
            sample_id = r['sample_id']
            canonical_ids.append(sample_id)
            if sample_id not in by_id or r['question'] != by_id[sample_id]['question']:
                issues.append({'sample_id': sample_id, 'issue': 'identity_mismatch'})
            trace = r.get('sag2_trace', {})
            fields.update(trace.keys())
            if len(r.get('retrieved_docs', [])) != 10:
                issues.append({'sample_id': sample_id, 'issue': 'not_top10'})
        chunks = []
        for mp in sorted(base.glob('chunks/chunk_*/chunk_manifest.json')):
            m = load(mp)
            checks = {f: sha(mp.parent / f) == m[key] for f, key in [
                ('search_results.json', 'search_results_sha256'), ('trace_results.json', 'trace_results_sha256')]}
            chunks.append({'path': str(mp.relative_to(ROOT)), 'sha256': sha(mp), 'hash_checks': checks,
                'model': m.get('llm_model'), 'source_config_id': m.get('source_config_id'),
                'temperature': m.get('llm_temperature'), 'official_commit': m.get('official_commit'),
                'provider_calls': m.get('llm_token_usage', {}).get('total_calls'),
                'total_tokens': m.get('llm_token_usage', {}).get('total_tokens'),
                'seconds': m.get('search_time_seconds')})
        prefix_path = OLD / f'02_hotpot_prospective/stage100/retrieval/trajectory_{trajectory}/search_results.merged.json'
        prefix = load(prefix_path)['records']
        prefix_by_id = {r['sample_id']: r for r in prefix}
        prefix_equal = all(r['question'] == prefix_by_id[r['sample_id']]['question'] and
                           r['retrieved_docs'] == prefix_by_id[r['sample_id']]['retrieved_docs'] and
                           r['sag2_trace'] == prefix_by_id[r['sample_id']]['sag2_trace']
                           for r in records if r['sample_id'] in prefix_by_id)
        report['trajectories'].append({'trajectory': trajectory, 'path': str(path.relative_to(ROOT)),
            'sha256': sha(path), 'questions': len(records), 'unique_ids': len(set(canonical_ids)),
            'sample_ids': canonical_ids, 'identity_issues': issues, 'trace_field_counts': dict(fields),
            'metadata': {k: v for k, v in data['metadata'].items() if k != 'source_chunks'},
            'stage100_prefix_equal': prefix_equal, 'stage100_overlap': len(set(canonical_ids) & set(prefix_by_id)),
            'chunks': chunks})
    return report


def probe_environment():
    from dotenv import dotenv_values
    import psutil
    d = dotenv_values(ROOT / '.env')
    safe = ['STORAGE_PROFILE', 'MYSQL_HOST', 'MYSQL_PORT', 'ES_HOST', 'ES_PORT',
            'EMBEDDING_BASE_URL', 'EMBEDDING_MODEL_NAME', 'EMBEDDING_DIMENSIONS', 'LLM_MODEL', 'LLM_BASE_URL']
    targets = [('mysql', d.get('MYSQL_HOST', 'localhost'), int(d.get('MYSQL_PORT', 3306))),
               ('elasticsearch', d.get('ES_HOST', 'localhost'), int(d.get('ES_PORT', 9200))),
               ('embedding', '127.0.0.1', 9011)]
    def probe(t):
        with socket.socket() as s:
            s.settimeout(3)
            code = s.connect_ex((t[1], t[2]))
        return {'service': t[0], 'host': t[1], 'port': t[2], 'connect_code': code, 'reachable': code == 0}
    with ThreadPoolExecutor() as pool:
        ports = list(pool.map(probe, targets))
    try:
        p = subprocess.run(['docker', 'ps', '--format', '{{.Names}} {{.Status}}'], capture_output=True, text=True, timeout=12)
        docker = {'returncode': p.returncode, 'stdout': p.stdout[:2000], 'stderr': p.stderr[:2000]}
    except subprocess.TimeoutExpired:
        docker = {'status': 'TIMEOUT_12_SECONDS'}
    processes = []
    for p in psutil.process_iter(['name', 'cmdline']):
        if (p.info['name'] or '').lower() not in ('python.exe', 'pythonw.exe', 'powershell.exe', 'pwsh.exe'):
            continue
        args = p.info['cmdline'] or []
        processes.append({'pid': p.pid, 'name': p.info['name'], 'scripts': [a for a in args
            if '\n' not in a and '\r' not in a and a.endswith(('.py', '.ps1')) and Path(a).is_file()]})
    return {'safe_configuration': {k: d.get(k) for k in safe}, 'ports': ports,
            'docker': docker, 'processes': processes, 'provider_calls': 0,
            'env_file_contents_or_credentials_exported': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.output_root
    if out.exists():
        raise FileExistsError(out)
    rows = load(ROOT / 'pipeline/evaluation/dataset/hotpotqa.json')
    assert len(rows) == len({r['_id'] for r in rows}) == 1000
    assert Counter(r['type'] for r in rows) == {'bridge': 811, 'comparison': 189}
    groups, duplicate_audit = grouped_questions(rows)
    splits = split_members(rows, groups)
    out.mkdir(parents=True)
    artifacts = {}
    artifacts['001_split/duplicate_audit.json'] = put(out / '001_split/duplicate_audit.json', duplicate_audit)
    for name, members in splits.items():
        rel = f'001_split/{name}_membership.json'
        artifacts[rel] = put(out / rel, members)
    split_report = {'seed': SEED, 'classification': 'historically exposed internal grouped holdout',
        'strata': COUNTS, 'membership_hashes': dict(artifacts),
        'group_sets_disjoint': all(not ({r['group_id'] for r in splits[a]} & {r['group_id'] for r in splits[b]})
                                   for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]),
        'train20_subset_train': {r['sample_id'] for r in splits['train20']} <= {r['sample_id'] for r in splits['train']},
        'labels_used_for_split': False,
        'dataset_sha256': sha(ROOT / 'pipeline/evaluation/dataset/hotpotqa.json'),
        'corpus_sha256': sha(ROOT / 'pipeline/evaluation/dataset/hotpotqa_corpus.json')}
    artifacts['001_split/split_manifest.json'] = put(out / '001_split/split_manifest.json', split_report)
    assets = audit_stage(rows)
    for t in assets['trajectories']:
        t['split_coverage'] = {name: len(set(t['sample_ids']) & {r['sample_id'] for r in members}) for name, members in splits.items()}
    artifacts['000_audit/stage200_assets.json'] = put(out / '000_audit/stage200_assets.json', assets)
    artifacts['000_audit/environment.json'] = put(out / '000_audit/environment.json', probe_environment())
    artifacts['000_audit/manual_repair_source.json'] = put(out / '000_audit/manual_repair_source.json', {
        'path': 'notes/hotpotqa_extraction_issue_log.md', 'sha256': sha(ROOT / 'notes/hotpotqa_extraction_issue_log.md'),
        'status': 'preserved; source text and label independence need audit before index admission'})
    put(out / 'artifact_manifest.json', {'artifacts': artifacts, 'script_sha256': sha(__file__),
        'status': 'SPLIT_FROZEN_ASSETS_QUARANTINED_RUNTIME_NOT_READY', 'provider_calls_added': 0,
        'train20_executed': False, 'test_scored': False})
    print(json.dumps({'output': str(out), 'split_counts': {k: len(v) for k,v in splits.items()},
        'duplicate_groups': sum(len(g) > 1 for g in groups), 'review_pairs': len(duplicate_audit['review_pairs']),
        'stage200_coverage': [t['split_coverage'] for t in assets['trajectories']], 'provider_calls': 0}))


if __name__ == '__main__':
    main()
