"""Render LongBench v2 items with the 0shot.txt prompt and write each model's token ids, as its server encodes a chat.

Usage: lb_tok.py <key> --data data.json --template 0shot.txt --tokenizer <model dir> --out <dir> [--nproc N]
key  min tokens  encoder                                              output
fl   24576       sglang encode_simple_chat, spec dsv4, chat mode       lbv2_fl_h12.{u32,counts.json}
q30  24576       HF apply_chat_template(add_generation_prompt=True)   lbv2_q30_h12.{u32,counts.json}
goss 786432      gpt-oss HF chat template, date line fixed            lbv2_goss_h15.{u32,counts.json}
goss512k 393216  same as goss                                          lbv2_goss512k_h15.{u32,counts.json}
The ids file holds every kept item (MIN <= tokens <= 1048576) as big-endian uint32, back to back in data order.
"""
import argparse, hashlib, json, multiprocessing as mp, re, struct, time
from pathlib import Path

KEYS = {'fl': (24576, 'lbv2_fl_h12'), 'q30': (24576, 'lbv2_q30_h12'),
        'goss': (786432, 'lbv2_goss_h15'), 'goss512k': (393216, 'lbv2_goss512k_h15')}
MAX_POOL, OUT, SPECIAL_FLOOR = 1048576, 0, 199998
A = None
PROMPTS = []
_tok = None


def render(template, item):
    # LongBench v2 pred.py, the order and .strip() of the official renderer
    return (template.replace('$DOC$', item['context'].strip()).replace('$Q$', item['question'].strip())
            .replace('$C_A$', item['choice_A'].strip()).replace('$C_B$', item['choice_B'].strip())
            .replace('$C_C$', item['choice_C'].strip()).replace('$C_D$', item['choice_D'].strip()))


def chat_ids(content):
    messages = [{'role': 'user', 'content': content}]
    if A.key == 'fl':
        from sglang.srt.entrypoints.openai.chat_encoding import encode_simple_chat
        return list(encode_simple_chat(tokenizer=_tok, spec='dsv4', messages=messages, thinking_mode='chat'))
    if A.key == 'q30':
        ids = _tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        if isinstance(ids, dict) or hasattr(ids, 'input_ids'):
            ids = ids['input_ids']
        return list(ids)
    text = _tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    dates = re.findall(r'Current date: \d{4}-\d\d-\d\d\n', text)
    if len(dates) != 1:
        raise ValueError('expected one Current date line, found %d' % len(dates))
    text = text.replace(dates[0], 'Current date: %s\n' % A.date, 1)
    return list(_tok(text, add_special_tokens=False)['input_ids'])


def encode(i):
    return i, chat_ids(PROMPTS[i])


def main():
    global A, _tok
    ap = argparse.ArgumentParser()
    ap.add_argument('key', choices=sorted(KEYS))
    ap.add_argument('--data', required=True)
    ap.add_argument('--template', required=True)
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--date', default='2026-10-27')
    ap.add_argument('--nproc', type=int, default=4)
    A = ap.parse_args()
    if not re.fullmatch(r'\d{4}-\d\d-\d\d', A.date):
        ap.error('date must be YYYY-MM-DD')
    min_tokens, name = KEYS[A.key]
    goss = A.key.startswith('goss')
    t0 = time.time()
    template = Path(A.template).read_text()
    data_raw = Path(A.data).read_bytes()
    items = json.loads(data_raw)
    PROMPTS.extend(render(template, it) for it in items)
    out = Path(A.out)
    out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer
    _tok = AutoTokenizer.from_pretrained(A.tokenizer)  # loaded before the fork, shared by the workers
    if A.key == 'fl':
        from sglang.srt.entrypoints.openai.chat_encoding import encode_simple_chat  # noqa: F401
    base_special = sum(t >= SPECIAL_FLOOR for t in chat_ids('x')) if goss else 0
    rows = [None] * len(items)
    ids_path = out / f'{name}.u32'
    with mp.get_context('fork').Pool(A.nproc) as pool, ids_path.open('xb') as f:
        off = 0
        for i, ids in pool.imap(encode, range(len(items)), chunksize=1):
            it, n = items[i], len(ids)
            rows[i] = {'id': it['_id'], 'domain': it['domain'], 'sub_domain': it['sub_domain'], 'length': it['length'],
                       'difficulty': it['difficulty'], 'rendered_bytes': len(PROMPTS[i].encode()), 'tokens': n,
                       'data_index': i}
            if goss:
                rows[i].update(special_extra=sum(t >= SPECIAL_FLOOR for t in ids) - base_special, max_id=max(ids))
            if min_tokens <= n and n + OUT <= MAX_POOL:
                blob = struct.pack(f'>{n}I', *ids)
                f.write(blob)
                rows[i].update(offset=off, prompt_sha256=hashlib.sha256(blob).hexdigest())
                off += n
    meta = {'model_key': 'goss' if goss else A.key, 'tokenizer_dir': Path(A.tokenizer).name, 'data': Path(A.data).name,
            'data_sha256': hashlib.sha256(data_raw).hexdigest(), 'template': Path(A.template).name,
            'template_sha256': hashlib.sha256(Path(A.template).read_bytes()).hexdigest(), 'ids_file': ids_path.name,
            'ids_sha256': hashlib.sha256(ids_path.read_bytes()).hexdigest(),
            'ids_format': 'big-endian uint32, item at offset (in tokens), length tokens',
            'min_tokens': min_tokens, 'max_pool': MAX_POOL, 'output_tokens': OUT, 'items': rows,
            'encoder': 'sglang encode_simple_chat dsv4 chat' if A.key == 'fl' else 'HF apply_chat_template add_generation_prompt=True',
            'seconds': round(time.time() - t0, 1)}
    if goss:
        meta.update(encoder_note='gpt-oss chat template, the Current date line fixed to %s, encoded with '
                                 'add_special_tokens=False' % A.date,
                    template_special_ids=base_special, special_floor=SPECIAL_FLOOR)
    (out / f'{name}.counts.json').open('x').write(json.dumps(meta, indent=1, sort_keys=True) + '\n')
    print(A.key, 'items', len(rows), 'with ids', sum('offset' in r for r in rows), 'ids_sha256', meta['ids_sha256'],
          'seconds', meta['seconds'])


if __name__ == '__main__':
    main()
