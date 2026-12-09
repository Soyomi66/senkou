#!/usr/bin/env python3
"""senkou の HTTP API サーバー（実験 0062）。Python 3.10+ の標準ライブラリだけで動く（pip install 不要）。

エンジン（build/senkou か build/senkou_35b の --serve）と Unix ソケットの NDJSON で話す。エンジンは自分で起動するか（-- の後ろにコマンド）、
起動済みのソケットへつなぐ（--sock）。トークン化（tokenizer.json の byte-level BPE）とチャットテンプレート（Qwen3.8 / Qwen4 を
Python で書き写したもの）、ツール呼び出しの解析と JSON Schema（anyOf / oneOf を含む）に合わせた引数の型合わせはここで行う。

  # 125B（Qwen3.8 Flash Next）をこのサーバーから起動（-- の後ろがエンジンのコマンド。--serve と --serve-sock はこちらで足す）
  python3 tools/senkou_server.py --port 8000 -- ./build/senkou --model $M --mtp $D --preset ja100 --cal $C --eps-pmin 0.05 --ban-ngram 0
  # ツール呼び出しやコードを出させるなら --ban-ngram 0（ja100 の 6-gram の繰り返し禁止は、ツール呼び出しの XML で正当に繰り返す
  # </parameter>\n<parameter= を禁じて呼び出しを壊す）
  # 起動済みのエンジンへ
  python3 tools/senkou_server.py --port 8000 --sock /tmp/senkou.sock --arch qwen4-35b

エンドポイント:
  GET  /v1/models
  POST /v1/chat/completions   OpenAI（stream、tools、tool_choice、reasoning_content、stop、max_tokens、temperature、top_p、top_k、min_p、seed、
                              chat_template_kwargs.enable_thinking、reasoning_effort）
  POST /v1/responses          OpenAI Responses（input の文字列 / 項目の列、instructions、function の tools、stream）
  POST /v1/messages           Anthropic Messages（system、content のブロック、tools、tool_use / tool_result、thinking、stop_sequences、stream）
  GET  /health                エンジンの状態
  GET  /metrics               JSON（?format=prom か Accept: text/plain で Prometheus の文字列）
"""
import argparse
import asyncio
import codecs
import collections
import contextlib
import json
import os
import re
import select
import signal
import subprocess
import sys
import threading
import time
import unicodedata
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _env_dir(name):
    v = os.environ.get(name, '')
    return Path(v).expanduser() if v else None


# tokenizer.json（+ chat_template）のあるフォルダ。--tokenizer > 環境変数 > エンジンの --model から推定（find_tokenizer_dir）
TOKENIZERS = {
    'qwen3.8-125b': _env_dir('SENKOU_TOKENIZER_QWEN38'),
    'qwen4-35b': _env_dir('SENKOU_TOKENIZER_QWEN4'),
}


def find_tokenizer_dir(spawn):
    """エンジンのコマンドの --model から tokenizer.json のあるフォルダを探す（HF のフォルダ直下か tokenizer-compat/、GGUF なら同じフォルダ）"""
    model = ''
    for i, a in enumerate(spawn or []):
        if a == '--model' and i + 1 < len(spawn):
            model = spawn[i + 1]
        elif a.startswith('--model='):
            model = a.split('=', 1)[1]
    if not model:
        return None
    m = Path(model).expanduser()
    base = m if m.is_dir() else m.parent
    for d in (base, base / 'tokenizer-compat', base / 'tokenizer'):
        if (d / 'tokenizer.json').exists():
            return d
    return None


# ============================================================================ トークナイザ（tokenizer.json の byte-level BPE）
def _bytes_to_unicode():
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


# Unicode の White_Space（Rust の regex の \s と同じ集合。Python の str.isspace は \x1c-\x1f も含むので使わない）
_WS = set('\t\n\x0b\x0c\r \x85\xa0     　') | {chr(c) for c in range(0x2000, 0x200b)}


def _cat(ch, cache={}):
    c = cache.get(ch)
    if c is None:
        c = unicodedata.category(ch)[0]
        cache[ch] = c
    return c


def pretokenize(s):
    """Qwen の分割の正規表現（tokenizer.json の Split）を手で書いたもの:
    (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+
    それぞれの位置で左の候補から順に試す（regex の leftmost-first と同じ）"""
    out = []
    i, n = 0, len(s)

    def is_lm(ch):
        return _cat(ch) in 'LM'

    def is_other(ch):  # [^\s\p{L}\p{M}\p{N}]
        return ch not in _WS and _cat(ch) not in 'LMN'

    while i < n:
        ch = s[i]
        # 1) 短縮形
        if ch == "'" and i + 1 < n:
            nx = s[i + 1:i + 3].lower()
            hit = None
            for suf in ('s', 't', 're', 've', 'm', 'll', 'd'):
                if nx.startswith(suf) or (suf == 's' and s[i + 1] == 'ſ'):
                    hit = suf
                    break
            if hit:
                out.append(s[i:i + 1 + len(hit)])
                i += 1 + len(hit)
                continue
        # 2) [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if is_lm(ch):
            j = i + 1
            while j < n and is_lm(s[j]):
                j += 1
            out.append(s[i:j])
            i = j
            continue
        if ch not in '\r\n' and _cat(ch) not in 'LN' and i + 1 < n and is_lm(s[i + 1]):
            j = i + 2
            while j < n and is_lm(s[j]):
                j += 1
            out.append(s[i:j])
            i = j
            continue
        # 3) \p{N}
        if _cat(ch) == 'N':
            out.append(ch)
            i += 1
            continue
        # 4) ' ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*'
        k = i + 1 if (ch == ' ' and i + 1 < n and is_other(s[i + 1])) else i
        if k < n and is_other(s[k]):
            j = k + 1
            while j < n and is_other(s[j]):
                j += 1
            while j < n and s[j] in '\r\n':
                j += 1
            out.append(s[i:j])
            i = j
            continue
        # 5〜7) 空白
        if ch in _WS:
            j = i
            while j < n and s[j] in _WS:
                j += 1
            last_nl = -1
            for q in range(j - 1, i - 1, -1):
                if s[q] in '\r\n':
                    last_nl = q
                    break
            if last_nl >= 0:  # \s*[\r\n]+
                out.append(s[i:last_nl + 1])
                i = last_nl + 1
                continue
            if j == n:  # \s+(?!\S) の終わり
                out.append(s[i:j])
                i = j
                continue
            if j - 1 > i:  # \s+(?!\S): 最後の 1 個を次の語に残す
                out.append(s[i:j - 1])
                i = j - 1
                continue
            out.append(s[i:j])  # \s+
            i = j
            continue
        out.append(ch)  # ここには来ないはず
        i += 1
    return out


class Tokenizer:
    def __init__(self, folder):
        j = json.loads((Path(folder) / 'tokenizer.json').read_text(encoding='utf-8'))
        m = j['model']
        self.vocab = m['vocab']
        self.ignore_merges = bool(m.get('ignore_merges'))
        self.ranks = {}
        for r, mg in enumerate(m['merges']):
            a, b = mg.split(' ', 1) if isinstance(mg, str) else mg
            self.ranks[(a, b)] = r
        self.id2tok = {v: k for k, v in self.vocab.items()}
        self.added = {}
        self.special = set()
        for t in j.get('added_tokens', []):
            self.added[t['content']] = t['id']
            self.id2tok[t['id']] = t['content']
            if t.get('special'):
                self.special.add(t['id'])
        norm = j.get('normalizer') or {}
        self.nfc = norm.get('type') == 'NFC' or any(x.get('type') == 'NFC' for x in norm.get('normalizers', []) if isinstance(x, dict))
        self.b2u = _bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        pats = sorted(self.added, key=len, reverse=True)
        self.added_re = re.compile('|'.join(re.escape(p) for p in pats)) if pats else None
        self.cache = {}
        self.id_bytes = {}

    def _bpe(self, word):
        if self.ignore_merges and word in self.vocab:
            return [self.vocab[word]]
        c = self.cache.get(word)
        if c is not None:
            return c
        parts = list(word)
        while len(parts) > 1:
            best, bi = None, -1
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best is None or r < best):
                    best, bi = r, i
            if best is None:
                break
            a, b = parts[bi], parts[bi + 1]
            merged, i = [], 0
            while i < len(parts):
                if i < len(parts) - 1 and parts[i] == a and parts[i + 1] == b:
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(parts[i])
                    i += 1
            parts = merged
        ids = [self.vocab[p] for p in parts]
        if len(self.cache) < 200000:
            self.cache[word] = ids
        return ids

    def _encode_plain(self, text, out):
        if not text:
            return
        if self.nfc:
            text = unicodedata.normalize('NFC', text)
        for piece in pretokenize(text):
            out.extend(self._bpe(''.join(self.b2u[b] for b in piece.encode('utf-8'))))

    def encode(self, text, allow_special=True):
        out = []
        if allow_special and self.added_re:
            pos = 0
            for mt in self.added_re.finditer(text):
                self._encode_plain(text[pos:mt.start()], out)
                out.append(self.added[mt.group(0)])
                pos = mt.end()
            self._encode_plain(text[pos:], out)
        else:
            self._encode_plain(text, out)
        return out

    def token_bytes(self, i):
        b = self.id_bytes.get(i)
        if b is None:
            t = self.id2tok.get(i, '')
            if i in self.added.values() and t in self.added:
                b = t.encode('utf-8')
            else:
                b = bytes(self.u2b[c] for c in t if c in self.u2b) if all(c in self.u2b for c in t) else t.encode('utf-8')
            self.id_bytes[i] = b
        return b

    def decode(self, ids, skip_special=False):
        return b''.join(self.token_bytes(i) for i in ids if not (skip_special and i in self.special)).decode('utf-8', errors='replace')


class StreamDecoder:
    """トークンを足すたびに、確定した文字だけを返す（UTF-8 の途中は次まで持つ）"""

    def __init__(self, tok):
        self.tok = tok
        self.dec = codecs.getincrementaldecoder('utf-8')(errors='replace')

    def add(self, ids):
        return self.dec.decode(b''.join(self.tok.token_bytes(i) for i in ids))

    def flush(self):
        return self.dec.decode(b'', final=True)


# ============================================================================ チャットテンプレート（モデルの chat_template.jinja を書き写したもの）
def tojson(x):  # HF の chat template の tojson（ensure_ascii=False、区切りは既定）
    return json.dumps(x, ensure_ascii=False)


def _content_text(content, qwen4=False):
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        s = ''
        for it in content:
            if isinstance(it, str):
                s += it
            elif isinstance(it, dict):
                t = it.get('type')
                if t in ('text', 'input_text', 'output_text') or (t is None and 'text' in it):
                    s += it.get('text') or ''
                elif t in ('image', 'image_url', 'input_image'):
                    s += '<|vision_start|><|image_pad|><|vision_end|>'
                else:
                    raise ValueError(f'unsupported content part type {t!r}')
        return s
    if qwen4:
        return tojson(content)
    raise ValueError('unexpected content type')


def _args_dict(a):
    if a is None or a == '':
        return {}
    if isinstance(a, str):
        try:
            v = json.loads(a)
        except json.JSONDecodeError as e:
            raise ValueError(f'tool call arguments are not JSON: {e}')
        if not isinstance(v, dict):
            raise ValueError('tool call arguments must be a JSON object')
        return v
    return a


def render_qwen38(messages, tools=None, enable_thinking=True, reasoning_effort=None, add_generation_prompt=True):
    if not messages:
        raise ValueError('No messages provided.')
    out = []
    ri = ''
    if enable_thinking is None or enable_thinking is True:
        eff = reasoning_effort or 'xhigh'
        if eff not in ('xhigh', 'medium', 'low'):
            raise ValueError(f'Unexpected reasoning effort {eff}')
        if eff == 'xhigh':
            ri = 'Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.'
        elif eff == 'low':
            ri = 'Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.'
    if tools:
        out.append('<|im_start|>system\n')
        if ri:
            out.append(ri + '\n\n')
        out.append('# Tools\n\nYou have access to the following functions:\n\n<tools>')
        for t in tools:
            out.append('\n' + tojson(t))
        out.append('\n</tools>')
        out.append('\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>')
        if messages[0]['role'] == 'system':
            c = _content_text(messages[0].get('content')).strip()
            if c:
                out.append('\n\n' + c)
        out.append('<|im_end|>\n')
    else:
        if messages[0]['role'] == 'system':
            c = _content_text(messages[0].get('content')).strip()
            if c:
                out.append('<|im_start|>system\n' + (ri + '\n\n' if ri else '') + c + '<|im_end|>\n')
            elif ri:
                out.append('<|im_start|>system\n' + ri + '<|im_end|>\n')
        elif ri:
            out.append('<|im_start|>system\n' + ri + '<|im_end|>\n')
    multi, last_q = True, len(messages) - 1
    for idx in range(len(messages) - 1, -1, -1):
        m = messages[idx]
        if multi and m['role'] == 'user':
            c = _content_text(m.get('content')).strip()
            if not (c.startswith('<tool_response>') and c.endswith('</tool_response>')):
                multi, last_q = False, idx
    if multi:
        raise ValueError('No user query found in messages.')
    for i, m in enumerate(messages):
        c = _content_text(m.get('content')).strip()
        role = m['role']
        if role == 'system':
            if i != 0:
                raise ValueError('System message must be at the beginning.')
        elif role == 'user':
            out.append('<|im_start|>user\n' + c + '<|im_end|>\n')
        elif role == 'assistant':
            rc = m.get('reasoning_content')
            rc = rc.strip() if isinstance(rc, str) else ''
            out.append('<|im_start|>assistant\n<think>\n' + rc + '\n</think>\n\n' + c)  # preserve_thinking は未指定（= 常に残す）
            tcs = m.get('tool_calls') or []
            for k, tc in enumerate(tcs):
                f = tc.get('function', tc)
                if k == 0:
                    out.append(('\n\n' if c.strip() else '') + '<tool_call>\n<function=' + f['name'] + '>\n')
                else:
                    out.append('\n<tool_call>\n<function=' + f['name'] + '>\n')
                if f.get('arguments') not in (None, ''):
                    for an, av in _args_dict(f.get('arguments')).items():
                        out.append('<parameter=' + an + '>\n' + (av if isinstance(av, str) else tojson(av)) + '\n</parameter>\n')
                out.append('</function>\n</tool_call>')
            out.append('<|im_end|>\n')
        elif role == 'tool':
            if i > 0 and messages[i - 1]['role'] != 'tool':
                out.append('<|im_start|>user')
            out.append('\n<tool_response>\n' + c + '\n</tool_response>')
            if i == len(messages) - 1 or messages[i + 1]['role'] != 'tool':
                out.append('<|im_end|>\n')
        else:
            raise ValueError('Unexpected message role.')
    if add_generation_prompt:
        out.append('<|im_start|>assistant\n')
        out.append('<think>\n\n</think>\n\n' if enable_thinking is False else '<think>\n')
    return ''.join(out)


def render_qwen4(messages, tools=None, enable_thinking=None, reasoning_effort=None, add_generation_prompt=True, preserve_thinking=True):
    if enable_thinking is None:
        effort = reasoning_effort if reasoning_effort is not None else 'high'
    elif enable_thinking:
        if reasoning_effort == 'off':
            raise ValueError('Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.')
        effort = reasoning_effort if reasoning_effort is not None else 'high'
    else:
        if reasoning_effort is not None and reasoning_effort != 'off':
            raise ValueError(f'Conflicting thinking settings: enable_thinking=false with reasoning_effort={reasoning_effort}.')
        effort = 'off'
    if effort not in ('xhigh', 'high', 'low', 'off'):
        raise ValueError(f'Unexpected reasoning effort {effort}')
    out = ['<|im_start|>system\nReasoning effort is set to ' + effort + '.']
    if tools:
        out.append('\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n')
        for t in tools:
            if not isinstance(t, dict):
                raise ValueError('Unexpected tool spec')
            if t.get('type') == 'function' and 'function' in t:
                out.append(tojson(t))
            elif 'function' in t:
                out.append(tojson({'type': 'function', 'function': t['function']}))
            else:
                out.append(tojson({'type': 'function', 'function': t}))
            out.append('\n')
        out.append('</tools>\n\nIf you choose to call a function, use exactly this format:\n')
        out.append('<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>')
    out.append('<|im_end|>\n')
    # tool の結果を、直前の assistant の呼び出しの順に並べる（tool_call_id がすべて解決したときだけ）
    ordered, call_ids, pend, unresolved = [], [], [], False
    for m in list(messages) + [None]:
        if m is None or m.get('role') != 'tool':
            if not unresolved:
                pend.sort(key=lambda x: x[0])
            ordered += [x[1] for x in pend]
            pend, unresolved = [], False
            if m is not None:
                if m.get('role') == 'assistant':
                    call_ids = [str(c['id']) for c in (m.get('tool_calls') or []) if isinstance(c, dict) and c.get('id') is not None]
                ordered.append(m)
        else:
            c = m.get('content')
            if isinstance(c, list):
                if any(not isinstance(p, str) and (not isinstance(p, dict) or p.get('type') != 'text') for p in c):
                    unresolved = True
            elif c is not None and not isinstance(c, str):
                unresolved = True
            cid = m.get('tool_call_id')
            pos = None
            for k, x in enumerate(call_ids):
                if cid is not None and x == str(cid) and pos is None:
                    pos = k
            if pos is None:
                unresolved = True
            pend.append((pos if pos is not None else 0, m))
    last_user = -1
    if not preserve_thinking:
        for k, m in enumerate(ordered):
            if m.get('role') == 'user':
                last_user = k
    for k, m in enumerate(ordered):
        role = 'system' if m.get('role') == 'developer' else m.get('role')
        if role in ('system', 'user'):
            out.append('<|im_start|>' + role + '\n' + _content_text(m.get('content'), True) + '<|im_end|>\n')
        elif role == 'assistant':
            if not preserve_thinking and k < last_user:
                reasoning = ''
            elif 'reasoning_content' in m:
                reasoning = _content_text(m['reasoning_content'], True).strip()
            elif 'reasoning' in m:
                reasoning = _content_text(m['reasoning'], True).strip()
            else:
                reasoning = ''
            content = _content_text(m.get('content'), True).strip()
            out.append('<|im_start|>assistant\n<think>')
            out.append('</think>' if (effort == 'off' and not reasoning) else reasoning + '</think>')
            out.append(content)
            for tc in m.get('tool_calls') or []:
                f = tc.get('function') if isinstance(tc.get('function'), dict) else tc
                out.append('<tool_call>\n<function=' + str(f.get('name', '')) + '>\n')
                args = f.get('arguments')
                if isinstance(args, str) and args.strip():
                    args = _args_dict(args)
                if isinstance(args, dict):
                    for an, av in args.items():
                        out.append('<parameter=' + (an if isinstance(an, str) else tojson(an)) + '>\n' + (av if isinstance(av, str) else tojson(av)) + '\n</parameter>\n')
                out.append('</function>\n</tool_call>')
            out.append('<|im_end|>\n')
        elif role == 'tool':
            out.append('<|im_start|>tool\n' + _content_text(m.get('content'), True) + '\n<|im_end|>\n')
        else:
            raise ValueError(f"Unexpected message role {m.get('role')}")
    if add_generation_prompt:
        out.append('<|im_start|>assistant\n<think>')
        if effort == 'off':
            out.append('</think>')
    return ''.join(out)


# ============================================================================ ツール呼び出しの解析と、JSON Schema に合わせた型合わせ
TC_OPEN, TC_CLOSE, THINK_CLOSE = '<tool_call>', '</tool_call>', '</think>'
# ツール呼び出しは閉じたタグがすべてそろったものだけを受け付ける（<function=…> … </function>、各 <parameter=…> … </parameter>）
FN_FULL_RE = re.compile(r'\s*<function=([^>\n]+)>\n?(.*)</function>\s*', re.S)
PARAM_RE = re.compile(r'<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>', re.S)
_INT_RE = re.compile(r'^[+-]?\d+$')
_NUM_RE = re.compile(r'^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$')
_MISSING = object()


class _SchemaBudget(Exception):
    """スキーマの検査・型合わせの仕事量（再帰の深さ・呼び出し回数）の上限を超えた"""


class _Ctx:
    """1 回の validate / coerce の間の状態: 根のスキーマ、仕事量、いま評価中の (スキーマ, 値) の組（$ref の循環の検出）"""
    MAX_STEPS = 20000
    MAX_DEPTH = 64
    MAX_REGEX = 16  # RegexSandbox での評価の回数（1 回の上限は RegexSandbox.timeout）
    __slots__ = ('root', 'steps', 'active', 'regex_left')

    def __init__(self, root):
        self.root, self.steps, self.active, self.regex_left = root, 0, set(), self.MAX_REGEX

    def tick(self):
        self.steps += 1
        if self.steps > self.MAX_STEPS or len(self.active) > self.MAX_DEPTH:
            raise _SchemaBudget()


def _resolve_key(schema, root):
    """$ref をたどったスキーマと、循環の検出に使う鍵（最後にたどった先のノードの id）を返す"""
    key = schema
    seen = 0
    while isinstance(schema, dict) and '$ref' in schema and seen < 16:
        ref = schema['$ref']
        seen += 1
        if not isinstance(ref, str) or not ref.startswith('#'):
            break
        node = root
        for part in (ref[2:].split('/') if ref.startswith('#/') else []):
            part = part.replace('~1', '/').replace('~0', '~')
            if not isinstance(node, dict) or part not in node:
                return {}, id(key)
            node = node[part]
        key = node
        extra = {k: v for k, v in schema.items() if k != '$ref'}
        schema = {**node, **extra} if (extra and isinstance(node, dict)) else node
    return (schema if isinstance(schema, dict) else {}), id(key)


def _resolve(schema, root):
    return _resolve_key(schema, root)[0]


def _types_of(schema):
    t = schema.get('type')
    if isinstance(t, list):
        return [x for x in t if isinstance(x, str)]
    if isinstance(t, str):
        return [t]
    if 'properties' in schema or 'additionalProperties' in schema:
        return ['object']
    if 'items' in schema or 'prefixItems' in schema:
        return ['array']
    return []


def _type_ok(v, t):
    if t == 'string':
        return isinstance(v, str)
    if t == 'integer':
        return isinstance(v, int) and not isinstance(v, bool)
    if t == 'number':
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if t == 'boolean':
        return isinstance(v, bool)
    if t == 'null':
        return v is None
    if t == 'array':
        return isinstance(v, list)
    if t == 'object':
        return isinstance(v, dict)
    return True


def json_eq(a, b):
    """JSON の値としての等しさ（Python の == と違い、true と 1、false と 0 は別。1 と 1.0 は同じ数）"""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(json_eq(a[k], b[k]) for k in a)
    if type(a) is not type(b):
        return False
    return a == b


def _json_in(v, seq):
    return isinstance(seq, list) and any(json_eq(v, e) for e in seq)


def validate(v, schema, root=None):
    """型・enum・const・anyOf / oneOf（ちょうど 1 つ）/ allOf・入れ子（items / properties / required）を見る簡単な検査。
    $ref の循環や仕事量の上限に当たったら False（例外は出さない）"""
    ctx = _Ctx(root if root is not None else schema)
    try:
        return _validate(v, schema, ctx)
    except (_SchemaBudget, RecursionError):
        return False


def _validate(v, schema, ctx):
    ctx.tick()
    schema, key = _resolve_key(schema, ctx.root)
    if not schema:
        return True
    guard = ('v', key, id(v))
    if guard in ctx.active:  # 値を進めずに同じスキーマへ戻った（$ref の循環）: この道では合わない
        return False
    ctx.active.add(guard)
    try:
        return _validate_body(v, schema, ctx)
    finally:
        ctx.active.discard(guard)


def _validate_body(v, schema, ctx):
    if 'const' in schema and not json_eq(v, schema['const']):
        return False
    if 'enum' in schema and not _json_in(v, schema['enum']):
        return False
    if isinstance(schema.get('anyOf'), list) and not any(_validate(v, s, ctx) for s in schema['anyOf']):
        return False
    if isinstance(schema.get('oneOf'), list) and sum(1 for s in schema['oneOf'] if _validate(v, s, ctx)) != 1:
        return False
    if isinstance(schema.get('allOf'), list) and not all(_validate(v, s, ctx) for s in schema['allOf']):
        return False
    ts = _types_of(schema)
    if ts and not any(_type_ok(v, t) for t in ts):
        return False
    if isinstance(v, list):
        pre = schema.get('prefixItems') if isinstance(schema.get('prefixItems'), list) else []
        for i, x in enumerate(v):
            sub = pre[i] if i < len(pre) else schema.get('items')
            if isinstance(sub, dict) and not _validate(x, sub, ctx):
                return False
    if isinstance(v, dict):
        props = schema.get('properties') if isinstance(schema.get('properties'), dict) else {}
        for k in schema.get('required') or []:
            if k not in v:
                return False
        ap = schema.get('additionalProperties')
        for k, x in v.items():
            if k in props:
                if not _validate(x, props[k], ctx):
                    return False
            elif isinstance(ap, dict) and not _validate(x, ap, ctx):
                return False
            elif ap is False:
                return False
    return True


def _parse_scalar(text, t):
    s = text.strip()
    if t == 'integer':
        if _INT_RE.match(s):
            return int(s)
        if _NUM_RE.match(s):
            f = float(s)
            if f.is_integer():
                return int(f)
        return _MISSING
    if t == 'number':
        if _INT_RE.match(s):
            return int(s)
        if _NUM_RE.match(s):
            return float(s)
        return _MISSING
    if t == 'boolean':
        if s.lower() in ('true', 'false'):
            return s.lower() == 'true'
        return _MISSING
    if t == 'null':
        return None if s.lower() in ('null', 'none', '') else _MISSING
    if t in ('array', 'object'):
        try:
            v = json.loads(s)
        except (json.JSONDecodeError, ValueError, RecursionError):
            return _MISSING
        return v if _type_ok(v, t) else _MISSING
    if t == 'string':
        return text
    return _MISSING


# 文字列を合わせるときに試す型の順（具体的なものを先に、文字列は最後）
_ORDER = ['null', 'boolean', 'integer', 'number', 'array', 'object', 'string']


def coerce(value, schema, root=None):
    """value（モデルが書いた文字列か、JSON で読んだ値）を schema に合わせる。すでに合っている値はそのまま。
    anyOf / oneOf は、そのままで合う枝があればそのまま、なければ合わせられる枝（_ORDER の順）を使う。どちらも、合わせた結果が
    スキーマ全体（oneOf はちょうど 1 つの枝）に合うときだけ採る。合わせられなければ元の値を返す（呼ぶ側の検証に任せる）。
    $ref の循環や仕事量の上限に当たったら元の値"""
    ctx = _Ctx(root if root is not None else schema)
    try:
        r = _coerce(value, schema, ctx)
        if r is not value and not _validate(r, schema, ctx) and _validate(value, schema, ctx):
            return value
        return r
    except (_SchemaBudget, RecursionError):
        return value


def _coerce(value, schema, ctx):
    ctx.tick()
    schema, key = _resolve_key(schema, ctx.root)
    if not schema:
        return value
    guard = ('c', key, id(value))
    if guard in ctx.active:  # $ref の循環: これ以上は合わせない
        return value
    ctx.active.add(guard)
    try:
        return _coerce_body(value, schema, ctx)
    finally:
        ctx.active.discard(guard)


def _coerce_body(value, schema, ctx):
    for key in ('anyOf', 'oneOf'):
        br = schema.get(key)
        if isinstance(br, list) and br:
            base = {k: v for k, v in schema.items() if k not in ('anyOf', 'oneOf')}
            branches = [{**base, **_resolve(b, ctx.root)} if base else _resolve(b, ctx.root) for b in br]
            whole = schema
            for b in branches:
                if _validate(value, b, ctx) and not (isinstance(value, str) and _string_prefers_other(value, branches, ctx)):
                    r = _deep(value, b, ctx)
                    if _validate(r, whole, ctx):
                        return r
            cands = sorted(branches, key=lambda b: min([_ORDER.index(t) for t in _types_of(b) if t in _ORDER] or [len(_ORDER)]))
            for b in cands:
                r = _coerce(value, b, ctx)
                if _validate(r, b, ctx) and _validate(r, whole, ctx):
                    return r
            return value
    if 'allOf' in schema and isinstance(schema['allOf'], list):
        merged = {k: v for k, v in schema.items() if k != 'allOf'}
        for s in schema['allOf']:
            s = _resolve(s, ctx.root)
            for k, v in s.items():
                if k == 'properties' and isinstance(v, dict):
                    merged['properties'] = {**(merged.get('properties') or {}), **v}
                elif k == 'required' and isinstance(v, list):
                    merged['required'] = list(dict.fromkeys((merged.get('required') or []) + v))
                else:
                    merged.setdefault(k, v)
        return _coerce(value, merged, ctx)
    if 'enum' in schema and isinstance(value, str) and not _json_in(value, schema['enum']):
        for e in schema['enum'] if isinstance(schema['enum'], list) else []:
            if not isinstance(e, str) and (json.dumps(e) == value.strip() or str(e) == value.strip()):
                return e
    if 'const' in schema and isinstance(value, str) and not json_eq(value, schema['const']):
        c = schema['const']
        if json.dumps(c) == value.strip() or str(c) == value.strip():
            return c
    ts = _types_of(schema)
    if not ts:
        return value
    if any(_type_ok(value, t) for t in ts):
        for t in ts:
            if _type_ok(value, t):
                return _deep(value, {**schema, 'type': t}, ctx)
    if isinstance(value, str):
        for t in sorted(ts, key=lambda t: _ORDER.index(t) if t in _ORDER else 99):
            r = _parse_scalar(value, t)
            if r is not _MISSING:
                return _deep(r, {**schema, 'type': t}, ctx)
        return value
    # 文字列でない値を合わせる（整数値の float → integer、数 → 文字列など）
    for t in ts:
        if t == 'integer' and isinstance(value, float) and value.is_integer():
            return int(value)
        if t == 'string' and isinstance(value, (int, float)) and not isinstance(value, bool):
            return json.dumps(value)
        if t == 'string' and isinstance(value, (list, dict)):
            return json.dumps(value, ensure_ascii=False)
    return value


def _string_prefers_other(s, branches, ctx):
    """文字列 s がそのまま string の枝に合っていても、より具体的な枝（数・真偽・null・配列・オブジェクト）に読めるならそちらを選ぶ。
    ただし string の枝が enum / const / pattern でその値を指しているときは文字列のまま"""
    for b in branches:
        if 'string' in _types_of(b) and _string_claims(s, b, ctx):
            return False
    for b in branches:
        for t in _types_of(b):
            if t != 'string':
                r = _parse_scalar(s, t)
                if r is not _MISSING and _validate(r, {**b, 'type': t}, ctx):
                    return True
    return False


_FORMATS = {
    'date': re.compile(r'^\d{4}-\d{2}-\d{2}$'),
    'time': re.compile(r'^\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?$'),
    'date-time': re.compile(r'^\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|z|[+-]\d{2}:?\d{2})?$'),
    'email': re.compile(r'^[^@\s]+@[^@\s]+$'),
    'uuid': re.compile(r'^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$'),
    'uri': re.compile(r'^[a-zA-Z][a-zA-Z0-9+.-]*:'),
}


def _string_claims(s, b, ctx=None):
    """string の枝 b が、文字列 s をはっきり指しているか（enum / const が一致、pattern / 既知の format に合う）。
    pattern は RegexSandbox で評価する（評価できなければ指していないとみなす）"""
    if 'enum' in b and _json_in(s, b['enum']):
        return True
    if 'const' in b and json_eq(b['const'], s):
        return True
    if isinstance(b.get('pattern'), str) and (ctx is None or ctx.regex_left > 0):
        if ctx is not None:
            ctx.regex_left -= 1
        if REGEX.search(b['pattern'], s):
            return True
    f = b.get('format')
    if isinstance(f, str) and f in _FORMATS and _FORMATS[f].match(s.strip()):
        return True
    return False


# ---- 呼び手の書いた正規表現（JSON Schema の pattern）を、別のプロセスで時間を限って評価する
_REGEX_WORKER = r'''
import json, re, sys
for line in sys.stdin.buffer:
    try:
        p, s = json.loads(line)
        r = 1 if re.search(p, s) else 0
    except Exception:
        r = -1
    sys.stdout.write(str(r) + "\n")
    sys.stdout.flush()
'''
# 入れ子の量指定（(a+)+、(a*)*、(\w+\s?)* など）と後方参照は、評価する前に断る（破局的なバックトラックの典型）
_NESTED_QUANT_RE = re.compile(r'\((?:[^()\\]|\\.)*(?:[*+]|\{\d*,\d*\})(?:[^()\\]|\\.)*\)(?:[*+]|\{\d*,\d*\})')
_BACKREF_RE = re.compile(r'\\[1-9]|\(\?P=')


class RegexSandbox:
    """re.search(pattern, s) を子プロセスで評価する。時間切れなら子を kill して None（= 判定しない）。
    sre は GIL を握ったまま走るので、スレッドではイベントループの停止を防げない。結果は小さな LRU に覚える"""

    def __init__(self, timeout=0.25, max_pattern=512, max_subject=8192, cache=1024):
        self.timeout, self.max_pattern, self.max_subject, self.cache_n = timeout, max_pattern, max_subject, cache
        self.lock = threading.Lock()
        self.proc = None
        self.cache = collections.OrderedDict()
        self.timeouts = 0

    @staticmethod
    def unsafe(pattern):
        return bool(_NESTED_QUANT_RE.search(pattern) or _BACKREF_RE.search(pattern))

    def search(self, pattern, s):
        """True / False、評価しなかった（長すぎる・危ない・時間切れ・壊れた式）ときは None"""
        if len(pattern) > self.max_pattern or len(s) > self.max_subject or self.unsafe(pattern):
            return None
        key = (pattern, s)
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            r = self._run(pattern, s)  # 時間切れ（None）も覚える: 同じ式で何度も待たない
            self.cache[key] = r
            if len(self.cache) > self.cache_n:
                self.cache.popitem(last=False)
            return r

    def _run(self, pattern, s):
        try:
            if self.proc is None or self.proc.poll() is not None:
                self.proc = subprocess.Popen([sys.executable, '-I', '-c', _REGEX_WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                             stderr=subprocess.DEVNULL, bufsize=0)
            self.proc.stdin.write((json.dumps([pattern, s]) + '\n').encode())
            ready, _, _ = select.select([self.proc.stdout], [], [], self.timeout)
            if not ready:
                self.timeouts += 1
                self._kill()
                return None
            line = self.proc.stdout.readline().strip()
            return {b'1': True, b'0': False}.get(line)
        except (OSError, ValueError):
            self._kill()
            return None

    def _kill(self):
        p, self.proc = self.proc, None
        if p is not None:
            with contextlib.suppress(Exception):
                p.kill()
            with contextlib.suppress(Exception):
                p.wait(5)
            for f in (p.stdin, p.stdout):
                with contextlib.suppress(Exception):
                    f.close()

    def close(self):
        with self.lock:
            self._kill()


REGEX = RegexSandbox()


def _deep(v, schema, ctx):
    if isinstance(v, list):
        pre = schema.get('prefixItems') if isinstance(schema.get('prefixItems'), list) else []
        return [_coerce(x, pre[i] if i < len(pre) else schema.get('items') or {}, ctx) for i, x in enumerate(v)]
    if isinstance(v, dict):
        props = schema.get('properties') if isinstance(schema.get('properties'), dict) else {}
        ap = schema.get('additionalProperties')
        return {k: _coerce(x, props[k], ctx) if k in props else (_coerce(x, ap, ctx) if isinstance(ap, dict) else x) for k, x in v.items()}
    return v


def tool_name(t):
    if not isinstance(t, dict):
        return None
    f = t['function'] if isinstance(t.get('function'), dict) else t
    n = f.get('name')
    return n if isinstance(n, str) and n else None


def tool_params_schema(tools, name):
    for t in tools or []:
        f = t.get('function', t) if isinstance(t, dict) else {}
        if isinstance(f, dict) and f.get('name') == name:
            p = f.get('parameters') or f.get('input_schema') or {}
            return p if isinstance(p, dict) else {}
    return None


def parse_tool_call(block, tools):
    """<function=NAME><parameter=K>V</parameter>...</function> を {name, arguments(dict)} に。
    タグがそろっていない（閉じていない <function> / <parameter>、間に余計な文がある）なら None"""
    m = FN_FULL_RE.fullmatch(block)
    if not m:
        return None
    name = m.group(1).strip()
    if not name:
        return None
    inner = m.group(2)
    schema = tool_params_schema(tools, name) or {}
    props = schema.get('properties') if isinstance(schema.get('properties'), dict) else {}
    args = {}
    pos, n = 0, len(inner)
    while True:
        while pos < n and inner[pos].isspace():
            pos += 1
        if pos >= n:
            break
        pm = PARAM_RE.match(inner, pos)
        if not pm:
            return None
        pos = pm.end()
        k = pm.group(1).strip()
        raw = pm.group(2)
        sub = props.get(k)
        if sub is None:
            # 宣言のない引数: JSON に読めるなら読み、読めなければ文字列
            try:
                args[k] = json.loads(raw)
            except (json.JSONDecodeError, ValueError, RecursionError):
                args[k] = raw
        else:
            args[k] = coerce(raw, sub, schema)
    return {'name': name, 'arguments': args}


def _hold(s, tags):
    best = 0
    for tag in tags:
        for k in range(min(len(tag) - 1, len(s)), 0, -1):
            if s.endswith(tag[:k]):
                best = max(best, k)
                break
    return best


def _has_pattern(x, depth=0):
    if depth > 64:
        return True
    if isinstance(x, dict):
        return isinstance(x.get('pattern'), str) or any(_has_pattern(v, depth + 1) for v in x.values())
    if isinstance(x, list):
        return any(_has_pattern(v, depth + 1) for v in x)
    return False


class Parser:
    """生成した文を、思考・本文・ツール呼び出しに分ける（増えた分ずつ）。feed は [(種類, 値)] を返す。
    種類: reasoning（文字列）、content（文字列）、tool_call（{name, arguments}）。
    tool_mode が none か、宣言したツールがないなら <tool_call> はただの本文。ツール呼び出しとして出すのは、閉じたタグがそろい、
    名前が宣言したツールのものだけ（そうでない塊は本文に戻す）"""

    def __init__(self, thinking, tools, stops=(), tool_mode='auto'):
        self.mode = 'think' if thinking else 'content'
        self.buf = ''
        self.tools = tools or []
        self.names = {n for n in (tool_name(t) for t in self.tools) if n}
        self.parse_tools = tool_mode != 'none' and bool(self.names)
        self.isolate = self.parse_tools and _has_pattern(self.tools)  # 呼び手の正規表現を評価しうる: イベントループの外で解析する
        self.stops = [s for s in stops if s]
        self.tool_calls = []
        self.reasoning, self.content = '', ''
        self.stopped = None  # 止めた停止文字列
        self.lead = True

    def _take(self, n, final):
        piece = self.buf[:n]
        if self.lead:
            k = len(piece) - len(piece.lstrip('\n'))
            piece = piece[k:]
            if piece:
                self.lead = False
        if not final:
            keep = len(piece) - len(piece.rstrip('\n'))
            piece = piece[:len(piece) - keep]
            n -= keep
        self.buf = self.buf[n:]
        return piece

    def may_parse_tool(self, text, final=False):
        """この feed でツール呼び出しの解析（= スキーマの評価）が走りうるか"""
        return self.parse_tools and (self.mode == 'tool' or final or '<' in text)

    def _first_stop(self):
        best = None
        for s in self.stops:
            j = self.buf.find(s)
            if j >= 0 and (best is None or j < best[0]):
                best = (j, s)
        return best

    def feed(self, text, final=False):
        self.buf += text
        ev = []
        if self.stopped is not None:
            self.buf = ''
            return ev
        while True:
            if self.mode == 'think':
                i = self.buf.find(THINK_CLOSE)
                if i >= 0:
                    ev.append(('reasoning', self._take(i, True).rstrip('\n')))
                    self.buf = self.buf[len(THINK_CLOSE):]
                    self.mode, self.lead = 'content', True
                    continue
                h = 0 if final else _hold(self.buf, [THINK_CLOSE])
                ev.append(('reasoning', self._take(len(self.buf) - h, final)))
                break
            if self.mode == 'content':
                i = self.buf.find(TC_OPEN) if self.parse_tools else -1
                st = self._first_stop()  # いちばん前に現れた停止文字列で切る（配列の順ではない）
                if st is not None and (i < 0 or st[0] < i):
                    ev.append(('content', self._take(st[0], True)))
                    self.buf = ''
                    self.stopped = st[1]
                    return self._merge(ev)
                if i >= 0:
                    ev.append(('content', self._take(i, True).rstrip('\n')))
                    self.buf = self.buf[len(TC_OPEN):]
                    self.mode = 'tool'
                    continue
                h = 0 if final else _hold(self.buf, ([TC_OPEN] if self.parse_tools else []) + self.stops)
                ev.append(('content', self._take(len(self.buf) - h, final)))
                break
            if self.mode == 'tool':
                i = self.buf.find(TC_CLOSE)
                if i < 0:
                    if not final:
                        break
                    # 閉じないまま終わった（max_tokens など）: 実行できる呼び出しとしては出さず、本文に戻す
                    ev.append(('content', TC_OPEN + self.buf))
                    self.buf = ''
                    self.mode, self.lead = 'content', True
                    break
                block = self.buf[:i]
                self.buf = self.buf[i + len(TC_CLOSE):]
                tc = parse_tool_call(block, self.tools)
                if tc and tc['name'] in self.names:
                    self.tool_calls.append(tc)
                    ev.append(('tool_call', tc))
                else:
                    ev.append(('content', TC_OPEN + block + TC_CLOSE))
                self.mode, self.lead = 'content', True
        return self._merge(ev)

    def _merge(self, ev):
        out = []
        for k, v in ev:
            if k in ('reasoning', 'content') and not v:
                continue
            if k == 'reasoning':
                self.reasoning += v
            elif k == 'content':
                self.content += v
            out.append((k, v))
        return out


# ============================================================================ エンジンとの接続
class EngineError(Exception):
    pass


def _die_with_parent():
    """子（エンジン）で: 親（このサーバー）が死んだら SIGTERM を受ける（Linux の PR_SET_PDEATHSIG）。GPU のメモリを持ったまま残らないように"""
    try:
        import ctypes
        ctypes.CDLL('libc.so.6', use_errno=True).prctl(1, signal.SIGTERM)
    except Exception:  # noqa: BLE001
        pass


class EngineClient:
    """エンジンの NDJSON。生成は id ごとのキューへ、health / metrics の返事は要求に付けた id で待っている Future へ。
    どちらにも当たらない行（cancel の後に遅れて届いたトークン・done、時間切れの後の返事）は捨てる（dropped に数える）"""

    def __init__(self):
        self.reader = self.writer = None
        self.proc = None
        self.queues = {}
        self.waiters = {}
        self.ready = {}
        self.alive = False
        self.cancels = 0
        self.dropped = 0
        self.cancel_ack_timeout = 2.0
        self.stop_grace = 60.0   # shutdown を送ってから待つ秒
        self.term_wait = 10.0    # SIGTERM の後に待つ秒（過ぎたら SIGKILL）
        self._tasks = []

    async def spawn(self, cmd, sock, log=None, timeout=600):
        """エンジンを起動し、READY を待ってソケットへつなぐ。途中で失敗したら子を止めて刈り取ってから例外を出す"""
        args = list(cmd) + ['--serve', '--serve-sock', sock]
        self.proc = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE, stderr=log, limit=1 << 20, preexec_fn=_die_with_parent)
        try:
            while True:
                line = await self.proc.stdout.readline()
                if not line:
                    raise EngineError('engine exited before READY (see its stderr)')
                s = line.decode(errors='replace').strip()
                if s.startswith('READY'):
                    self.ready = json.loads(s[5:].strip() or '{}')
                    break
                print(f'engine: {s}', file=sys.stderr, flush=True)

            async def drain():  # READY の後の stdout も読み続ける（読まないとパイプが詰まってエンジンが止まる）
                while await self.proc.stdout.readline():
                    pass
            self._tasks.append(asyncio.get_running_loop().create_task(drain()))
            await self.connect(sock, timeout)
        except BaseException:
            await self.stop_child()
            raise

    async def stop_child(self, grace=None, term_wait=None):
        """自分で起動したエンジンを止める: shutdown を送って待つ → SIGTERM → 期限を過ぎたら SIGKILL。どの道でも wait() で刈り取る"""
        p = self.proc
        grace = self.stop_grace if grace is None else grace
        term_wait = self.term_wait if term_wait is None else term_wait
        try:
            if p is not None:
                if p.returncode is None and self.alive and grace > 0:
                    try:
                        await self.send({'op': 'shutdown'})
                        await asyncio.wait_for(p.wait(), grace)
                    except (asyncio.TimeoutError, EngineError, ConnectionError, OSError):
                        pass
                if p.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        p.terminate()
                    try:
                        await asyncio.wait_for(p.wait(), term_wait)
                    except asyncio.TimeoutError:
                        with contextlib.suppress(ProcessLookupError):
                            p.kill()
                        await p.wait()
                else:
                    await p.wait()
        except BaseException:
            if p is not None and p.returncode is None:  # 待っている間に取り消された: せめて殺す（刈り取りは asyncio の子の監視が行う）
                with contextlib.suppress(ProcessLookupError):
                    p.kill()
            raise
        finally:
            for t in self._tasks:
                t.cancel()
            self._tasks = []
            if self.writer is not None:
                with contextlib.suppress(Exception):
                    self.writer.close()

    async def connect(self, sock, timeout=600):
        t0 = time.time()
        while True:
            try:
                self.reader, self.writer = await asyncio.open_unix_connection(sock, limit=1 << 26)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if time.time() - t0 > timeout:
                    raise
                if self.proc is not None and self.proc.returncode is not None:
                    raise EngineError(f'engine exited (code {self.proc.returncode}) before its socket was ready')
                await asyncio.sleep(min(0.5, max(0.01, timeout / 10)))
        self.alive = True
        self._tasks.append(asyncio.get_running_loop().create_task(self._read_loop()))

    async def _read_loop(self):
        try:
            while True:
                line = await self.reader.readline()
                if not line:
                    break
                try:
                    m = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(m, dict):
                    continue
                rid = m.get('id')
                fut = self.waiters.pop(rid, None) if isinstance(rid, str) else None
                if fut is not None:
                    if not fut.done():
                        fut.set_result(m)
                    continue
                q = self.queues.get(rid) if isinstance(rid, str) else None
                if q is not None and m.get('type') in ('token', 'done', 'error'):
                    q.put_nowait(m)
                else:
                    self.dropped += 1
        finally:
            self.alive = False
            for q in list(self.queues.values()):
                q.put_nowait({'type': 'error', 'message': 'engine connection closed'})
            for fut in list(self.waiters.values()):
                if not fut.done():
                    fut.set_exception(EngineError('engine connection closed'))
            self.waiters.clear()

    async def send(self, obj):
        if not self.alive:
            raise EngineError('engine is not connected')
        self.writer.write((json.dumps(obj) + '\n').encode())
        await self.writer.drain()

    async def query(self, op, timeout=10, **kw):
        """制御の要求（health / metrics）。要求ごとの id を付け、同じ id の返事だけを受け取る"""
        cid = 'c' + uuid.uuid4().hex[:16]
        fut = asyncio.get_running_loop().create_future()
        self.waiters[cid] = fut
        try:
            await self.send({'op': op, 'id': cid, **kw})
            m = await asyncio.wait_for(fut, timeout)
        finally:
            self.waiters.pop(cid, None)
        if m.get('type') == 'error':
            raise EngineError(m.get('message', 'engine error'))
        return m

    async def _cancel_and_wait(self, rid, q):
        """cancel を送り、その要求の done（キャッシュの数などが載る）を待つ。間に来たトークンは捨てる"""
        self.cancels += 1
        try:
            await self.send({'op': 'cancel', 'id': rid})
        except (EngineError, ConnectionError, OSError):
            return {}
        loop = asyncio.get_running_loop()
        end = loop.time() + self.cancel_ack_timeout
        while True:
            rem = end - loop.time()
            if rem <= 0:
                return {}
            try:
                m = await asyncio.wait_for(q.get(), rem)
            except asyncio.TimeoutError:
                return {}
            if m.get('type') == 'done':
                return m
            if m.get('type') == 'error':
                return {}

    async def generate(self, prompt_ids, max_tokens, samp, stop_ids, cache_at=()):
        """('token', [ids]) を順に、最後に ('done', 情報) を yield する。
        トークンの yield に asend('cancel') を返すと、エンジンに止めさせて、その done を ('done', 情報) で返して終わる"""
        rid = 'q' + uuid.uuid4().hex[:16]
        q = asyncio.Queue()
        self.queues[rid] = q
        finished = False
        try:
            msg = {'op': 'submit', 'id': rid, 'prompt': prompt_ids, 'max_tokens': int(max_tokens), 'stop': list(stop_ids), **samp}
            if cache_at:
                msg['cache_at'] = list(cache_at)
            await self.send(msg)
            while True:
                m = await q.get()
                t = m.get('type')
                if t == 'token':
                    cmd = yield 'token', m['ids']
                    if cmd == 'cancel':
                        finished = True
                        ack = await self._cancel_and_wait(rid, q)
                        yield 'done', ack
                        return
                elif t == 'done':
                    finished = True
                    yield 'done', m
                    return
                else:
                    finished = True
                    raise EngineError(m.get('message', 'engine error'))
        finally:
            self.queues.pop(rid, None)
            if not finished and self.alive:  # 途中で抜けた（切断、例外、取り消し）: エンジンに止めさせる（返事は待たない。遅れた行は捨てる）
                self.cancels += 1
                try:
                    await self.send({'op': 'cancel', 'id': rid})
                except Exception:  # noqa: BLE001
                    pass


# ============================================================================ HTTP（asyncio の上の小さな HTTP/1.1）
class HttpError(Exception):
    def __init__(self, code, msg, kind='invalid_request_error', close=False):
        super().__init__(msg)
        self.code, self.msg, self.kind, self.close = code, msg, kind, close


REASONS = {200: 'OK', 400: 'Bad Request', 401: 'Unauthorized', 404: 'Not Found', 405: 'Method Not Allowed', 408: 'Request Timeout',
           413: 'Payload Too Large', 431: 'Request Header Fields Too Large', 500: 'Internal Server Error', 501: 'Not Implemented',
           503: 'Service Unavailable'}


class HttpLimits:
    """要求の読み取りの上限。ボディを溜める前にヘッダの大きさ・数・時間と、同時の接続数・溜めているボディの合計を見る"""

    def __init__(self, **kw):
        self.max_header_bytes = 64 << 10   # 要求行 + ヘッダ（chunked の trailer も）の合計
        self.max_headers = 100
        self.header_timeout = 30.0         # 最初のバイトからヘッダの終わりまで
        self.idle_timeout = 300.0          # keep-alive で次の要求を待つ
        self.read_timeout = 30.0           # ボディ: 1 回の読み取りで待つ
        self.body_timeout = 300.0          # ボディ: 全体
        self.max_body = 64 << 20
        self.max_conns = 256
        self.max_inflight_body = 512 << 20  # 全接続で溜めているボディの合計
        for k, v in kw.items():
            if not hasattr(self, k):
                raise TypeError(f'unknown limit {k}')
            setattr(self, k, v)


class ByteBudget:
    def __init__(self, total):
        self.total, self.used = total, 0

    def take(self, n):
        if self.used + n > self.total:
            return False
        self.used += n
        return True

    def give(self, n):
        self.used = max(0, self.used - n)


class ConnReader:
    """StreamReader の上に自前のバッファを持つ。要求の処理中に切断を見張る読み取り（fill）が先読みしても、
    パイプライン化された次の要求のバイトは失われない"""

    def __init__(self, reader, chunk=1 << 16):
        self.r, self.chunk = reader, chunk
        self.buf = bytearray()
        self.eof = False

    async def fill(self, timeout=None):
        """読めたバイト数（EOF なら 0）。timeout を過ぎたら asyncio.TimeoutError"""
        if self.eof:
            return 0
        coro = self.r.read(self.chunk)
        data = await (asyncio.wait_for(coro, timeout) if timeout is not None else coro)
        if not data:
            self.eof = True
            return 0
        self.buf += data
        return len(data)

    async def readline(self, limit, deadline, code=431):
        """\\n までの 1 行（\\n を含む）。EOF なら残り（不完全な行）を返す。limit を超えたら HttpError(code)"""
        loop = asyncio.get_running_loop()
        start = 0
        while True:
            i = self.buf.find(b'\n', start)
            if i >= 0:
                if i + 1 > limit:
                    raise HttpError(code, 'request header too large' if code == 431 else 'line too long', close=True)
                line = bytes(self.buf[:i + 1])
                del self.buf[:i + 1]
                return line
            if len(self.buf) > limit:
                raise HttpError(code, 'request header too large' if code == 431 else 'line too long', close=True)
            start = len(self.buf)
            rem = deadline - loop.time()
            if rem <= 0:
                raise HttpError(408, 'timed out reading the request', close=True)
            try:
                n = await self.fill(rem)
            except asyncio.TimeoutError:
                raise HttpError(408, 'timed out reading the request', close=True) from None
            if n == 0:
                line = bytes(self.buf)
                self.buf.clear()
                return line

    async def readexactly(self, n, read_timeout, deadline):
        loop = asyncio.get_running_loop()
        while len(self.buf) < n:
            rem = min(read_timeout, deadline - loop.time())
            if rem <= 0:
                raise HttpError(408, 'timed out reading the request body', close=True)
            try:
                got = await self.fill(rem)
            except asyncio.TimeoutError:
                raise HttpError(408, 'timed out reading the request body', close=True) from None
            if got == 0:
                raise asyncio.IncompleteReadError(bytes(self.buf), n)
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out


class Request:
    def __init__(self, method, path, query, headers, body, version='HTTP/1.1'):
        self.method, self.path, self.query, self.headers, self.body = method, path, query, headers, body
        self.version = version
        conn = {t.strip().lower() for t in headers.get('connection', '').split(',')}
        self.keep_alive = ('close' not in conn) if version == 'HTTP/1.1' else ('keep-alive' in conn)
        self.reserved = 0  # ByteBudget から借りているバイト数

    def json(self):
        try:
            v = json.loads(self.body or b'{}')
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as e:
            raise HttpError(400, f'invalid JSON body: {e}')
        if not isinstance(v, dict):
            raise HttpError(400, 'JSON body must be an object')
        return v


class Response:
    def __init__(self, writer, keep_alive=True):
        self.w = writer
        self.keep_alive = keep_alive
        self.started = False
        self.chunked = False
        self.closed = False

    async def send_json(self, code, obj, headers=None):
        await self.send_bytes(code, json.dumps(obj, ensure_ascii=False).encode(), 'application/json', headers)

    async def send_bytes(self, code, body, ctype, headers=None):
        h = [f'HTTP/1.1 {code} {REASONS.get(code, "OK")}', f'Content-Type: {ctype}', f'Content-Length: {len(body)}']
        if not self.keep_alive:
            h.append('Connection: close')
        for k, v in (headers or {}).items():
            h.append(f'{k}: {v}')
        self.started = True
        self.w.write(('\r\n'.join(h) + '\r\n\r\n').encode() + body)
        await self.w.drain()

    async def start_sse(self):
        self.started = self.chunked = True
        self.w.write(b'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n'
                     + (b'Connection: close\r\n' if not self.keep_alive else b'') + b'\r\n')
        await self.w.drain()

    async def sse(self, data, event=None):
        s = (f'event: {event}\n' if event else '') + 'data: ' + (data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)) + '\n\n'
        b = s.encode()
        self.w.write(f'{len(b):x}\r\n'.encode() + b + b'\r\n')
        await self.w.drain()

    async def end(self):
        if self.chunked and not self.closed:
            self.w.write(b'0\r\n\r\n')
            await self.w.drain()
        self.closed = True


_TOKEN_RE = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
_HEX_RE = re.compile(rb'[0-9A-Fa-f]{1,16}')


async def read_request(conn, lim=None, budget=None):
    """1 件の要求を読む。接続が閉じた・keep-alive の待ちが切れたら None。
    枠組みの誤り（Content-Length の重複・不正、Transfer-Encoding との併用、知らない転送符号化、上限超え、時間切れ）は
    close=True の HttpError（呼ぶ側はその接続を二度と使わない）"""
    lim = lim or HttpLimits()
    loop = asyncio.get_running_loop()
    if not conn.buf:
        try:
            if await conn.fill(lim.idle_timeout) == 0:
                return None
        except asyncio.TimeoutError:
            return None
    deadline = loop.time() + lim.header_timeout
    left = lim.max_header_bytes
    line = await conn.readline(left, deadline)
    for _ in range(4):  # 要求の前の空行は読み飛ばす（RFC 9112 2.2）
        if line not in (b'\r\n', b'\n'):
            break
        line = await conn.readline(left, deadline)
    if not line.endswith(b'\n'):
        return None
    left -= len(line)
    parts = line.decode('latin-1').rstrip('\r\n').split(' ')
    if len(parts) != 3 or not _TOKEN_RE.fullmatch(parts[0]) or not parts[1] or parts[2] not in ('HTTP/1.1', 'HTTP/1.0'):
        raise HttpError(400, 'bad request line', close=True)
    method, target, version = parts
    raw = []
    while True:
        h = await conn.readline(max(left, 0), deadline)
        left -= len(h)
        if left < 0:
            raise HttpError(431, 'request header too large', close=True)
        if h in (b'\r\n', b'\n'):
            break
        if not h.endswith(b'\n'):
            return None  # ヘッダの途中で閉じた
        if h[:1] in (b' ', b'\t'):
            raise HttpError(400, 'obsolete header line folding is not supported', close=True)
        name, sep, val = h.decode('latin-1').rstrip('\r\n').partition(':')
        if not sep or not _TOKEN_RE.fullmatch(name):
            raise HttpError(400, 'malformed header line', close=True)
        raw.append((name.lower(), val.strip(' \t')))
        if len(raw) > lim.max_headers:
            raise HttpError(431, 'too many header fields', close=True)
    headers = {}
    for k, v in raw:
        headers[k] = f'{headers[k]}, {v}' if k in headers else v
    cls = [v for k, v in raw if k == 'content-length']
    tes = [v for k, v in raw if k == 'transfer-encoding']
    body = b''
    reserved = 0
    try:
        if tes:
            if cls:
                raise HttpError(400, 'Content-Length together with Transfer-Encoding', close=True)
            if version != 'HTTP/1.1':
                raise HttpError(400, 'Transfer-Encoding in an HTTP/1.0 request', close=True)
            codings = [c.strip().lower() for v in tes for c in v.split(',')]
            if codings != ['chunked']:
                raise HttpError(501, f'unsupported transfer coding {", ".join(codings)!r}', close=True)
            body, reserved = await _read_chunked(conn, lim, budget, left, deadline)
        elif cls:
            vals = set()
            for v in cls:
                for p in v.split(','):
                    p = p.strip()
                    if not p.isascii() or not p.isdigit() or len(p) > 18:
                        raise HttpError(400, f'invalid Content-Length {v!r}', close=True)
                    vals.add(int(p))
            if len(vals) != 1:
                raise HttpError(400, 'conflicting Content-Length values', close=True)
            n = vals.pop()
            if n > lim.max_body:
                raise HttpError(413, 'body too large', close=True)
            if n:
                if budget is not None:
                    if not budget.take(n):
                        raise HttpError(503, 'server is busy (too many request bodies in flight)', 'server_error', close=True)
                    reserved = n
                body = await conn.readexactly(n, lim.read_timeout, loop.time() + lim.body_timeout)
    except BaseException:
        if budget is not None and reserved:
            budget.give(reserved)
        raise
    path, _, qs = target.partition('?')
    query = {}
    for kv in qs.split('&'):
        if kv:
            k, _, v = kv.partition('=')
            query[k] = v
    req = Request(method.upper(), path, query, headers, body, version)
    req.reserved = reserved
    return req


async def _read_chunked(conn, lim, budget, header_left, deadline):
    """Transfer-Encoding: chunked のボディを、max_body と ByteBudget の内側で読む。(ボディ, 借りたバイト数)"""
    loop = asyncio.get_running_loop()
    body_deadline = loop.time() + lim.body_timeout
    parts, total, reserved = [], 0, 0
    try:
        while True:
            line = await conn.readline(1024, min(body_deadline, loop.time() + lim.read_timeout), code=400)
            if not line.endswith(b'\n'):
                raise asyncio.IncompleteReadError(line, None)
            size_s = line.split(b';', 1)[0].strip(b' \t\r\n')
            if not _HEX_RE.fullmatch(size_s):
                raise HttpError(400, 'bad chunk size', close=True)
            size = int(size_s, 16)
            if size == 0:
                break
            total += size
            if total > lim.max_body:
                raise HttpError(413, 'body too large', close=True)
            if budget is not None:
                if not budget.take(size):
                    raise HttpError(503, 'server is busy (too many request bodies in flight)', 'server_error', close=True)
                reserved += size
            data = await conn.readexactly(size + 2, lim.read_timeout, body_deadline)
            if data[-2:] != b'\r\n':
                raise HttpError(400, 'chunk data is not followed by CRLF', close=True)
            parts.append(data[:-2])
        n_trailers = 0
        while True:  # trailer（読んで捨てる）
            h = await conn.readline(max(header_left, 0), body_deadline)
            header_left -= len(h)
            if header_left < 0:
                raise HttpError(431, 'request header too large', close=True)
            if h in (b'\r\n', b'\n'):
                break
            if not h.endswith(b'\n'):
                raise asyncio.IncompleteReadError(h, None)
            n_trailers += 1
            if n_trailers > lim.max_headers:
                raise HttpError(431, 'too many trailer fields', close=True)
    except BaseException:
        if budget is not None and reserved:
            budget.give(reserved)
        raise
    return b''.join(parts), reserved


# ============================================================================ サーバー本体
STOP_IDS_DEFAULT = (248044, 248046)  # <|endoftext|>、<|im_end|>（Qwen3.8 / Qwen4 の語彙で同じ）


def _reasoning_item_text(it):
    """Responses の reasoning 項目の文。自分の出力（summary は空、content に reasoning_text）を input に戻しても通す"""
    s = ''
    for x in it.get('summary') or []:
        if isinstance(x, dict) and isinstance(x.get('text'), str):
            s += x['text']
    if s:
        return s
    c = it.get('content')
    if isinstance(c, str):
        return c
    for x in c or []:
        if isinstance(x, str):
            s += x
        elif isinstance(x, dict) and x.get('type') in ('reasoning_text', 'summary_text', 'text', 'output_text', None) and isinstance(x.get('text'), str):
            s += x['text']
        elif isinstance(x, dict):
            raise HttpError(400, f"unsupported reasoning content part type {x.get('type')!r}")
    return s


class ToolPolicy:
    """tool_choice を解いた結果。mode: none（ツールを渡さず、<tool_call> は本文）/ auto（宣言した名前の呼び出しだけ）/
    required（宣言したどれかの呼び出しが要る）/ named（name の呼び出しが要る）。tools はプロンプトに載せ、解析で認めるツール"""

    def __init__(self, mode, tools, name=None):
        self.mode, self.name = mode, name
        if mode == 'none':
            self.tools = []
        elif mode == 'named':
            self.tools = [t for t in tools if tool_name(t) == name]
        else:
            self.tools = list(tools)

    def check(self, tool_calls):
        if self.mode == 'required' and not tool_calls:
            raise HttpError(500, 'the model did not produce a tool call although tool_choice requires one', 'api_error')
        if self.mode == 'named' and not any(t['name'] == self.name for t in tool_calls):
            raise HttpError(500, f'the model did not produce a call to {self.name!r} although tool_choice requires it', 'api_error')


def tool_policy(tools, choice, api):
    """tools（OpenAI の {type, function} の形にそろえたもの）と、各 API の tool_choice から ToolPolicy を作る。api: chat / responses / anthropic"""
    if not isinstance(tools, list):
        raise HttpError(400, 'tools must be an array')
    names = [tool_name(t) for t in tools]
    if any(n is None for n in names):
        raise HttpError(400, 'each tool needs a function name')
    mode, name = 'auto', None
    if choice is None:
        pass
    elif api == 'anthropic':
        typ = choice.get('type') if isinstance(choice, dict) else None
        if typ == 'auto':
            mode = 'auto'
        elif typ == 'any':
            mode = 'required'
        elif typ == 'none':
            mode = 'none'
        elif typ == 'tool':
            mode, name = 'named', choice.get('name')
        else:
            raise HttpError(400, f'unsupported tool_choice {choice!r}')
    elif isinstance(choice, str):
        if choice not in ('none', 'auto', 'required'):
            raise HttpError(400, f'unsupported tool_choice {choice!r}')
        mode = choice
    elif isinstance(choice, dict) and choice.get('type') == 'function':
        f = choice.get('function') if isinstance(choice.get('function'), dict) else {}
        mode, name = 'named', f.get('name') or choice.get('name')
    else:
        raise HttpError(400, f'unsupported tool_choice {choice!r}')
    if mode == 'named':
        if not isinstance(name, str) or not name:
            raise HttpError(400, 'tool_choice must name a function')
        if name not in names:
            raise HttpError(400, f'tool_choice names {name!r}, which is not in tools')
    if mode in ('required', 'named') and not tools:
        raise HttpError(400, f'tool_choice {mode} needs at least one tool')
    return ToolPolicy(mode, tools, name)


class App:
    def __init__(self, engine, tok, arch, model_name, max_tokens_default=4096, api_key='', thinking_default=None, log=None, limits=None):
        self.engine, self.tok, self.arch, self.model_name = engine, tok, arch, model_name
        self.max_tokens_default = max_tokens_default
        self.api_key = api_key
        self.thinking_default = thinking_default
        self.t_start = time.time()
        self.http = {'requests': 0, 'errors': 0, 'chat': 0, 'responses': 0, 'messages': 0, 'cancelled': 0, 'rejected_conns': 0}
        self.log = log
        self.stop_ids = [i for i in STOP_IDS_DEFAULT if i in tok.id2tok]
        self.log_raw = False
        self.limits = limits or HttpLimits()
        self.body_budget = ByteBudget(self.limits.max_inflight_body)
        self.n_conns = 0

    # ---- 共通: テンプレート → トークン → 生成（イベントの列）
    def render(self, messages, tools, thinking, effort):
        """thinking は resolve_thinking で決めた bool（解析にも同じ値を渡す）"""
        if self.arch == 'qwen4-35b':
            return render_qwen4(messages, tools, enable_thinking=thinking, reasoning_effort=effort)
        return render_qwen38(messages, tools, enable_thinking=thinking, reasoning_effort=effort)

    def thinking_on(self, thinking):
        if thinking is None:
            thinking = self.thinking_default
        if thinking is None:
            return True  # 両方のテンプレートの既定は思考あり
        return bool(thinking)

    def resolve_thinking(self, thinking, effort=None):
        """要求の指定（なければ --thinking、それもなければテンプレートの既定）から、思考の有無を 1 回だけ決める。
        テンプレート（<think> を開くか）と解析（最初を思考として読むか）の両方にこの値を渡す"""
        if effort in ('off', 'none'):
            return False
        if thinking is None and effort is not None:
            return True  # 思考の強さを明示した要求は、サーバーの既定より優先して思考あり
        return self.thinking_on(thinking)

    def render_or_400(self, messages, tools, thinking, effort):
        try:
            return self.render(messages, tools or None, thinking, effort)
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise HttpError(400, f'cannot render the conversation: {e}')

    async def _feed(self, parser, piece, final=False):
        # 呼び手のスキーマの pattern を評価しうる解析は、イベントループの外（スレッド。正規表現そのものは RegexSandbox の子プロセス）で行う
        if parser.isolate and parser.may_parse_tool(piece, final):
            return await asyncio.to_thread(parser.feed, piece, final)
        return parser.feed(piece, final)

    async def run(self, prompt_text, thinking, tools, samp, max_tokens, stops, policy=None):
        """('reasoning'|'content'|'tool_call', 値) を yield し、最後に ('end', 情報)。thinking は bool（resolve_thinking の結果）。
        policy（ToolPolicy）が required / named なのに、その呼び出しがなければ HttpError"""
        policy = policy or ToolPolicy('auto' if tools else 'none', tools or [])
        ids = self.tok.encode(prompt_text)
        parser = Parser(bool(thinking), policy.tools, stops, policy.mode)
        dec = StreamDecoder(self.tok)
        raw_text = ""
        n_out = 0  # 受け取った出力トークンの数（停止文字列でこちらから止めたときも正しい数を返す）
        info = {'prompt_tokens': len(ids), 'cached_tokens': 0}
        # 計測用の ignore_eos（SGLang / vLLM と同じ拡張）: EOS と終わりの特殊トークンで止めず max_tokens まで出す
        gen = self.engine.generate(ids, max_tokens, samp, [] if samp.get('ignore_eos') else self.stop_ids, self.cache_points(ids))
        try:
            async for kind, v in gen:
                if kind == 'token':
                    n_out += len(v)
                    piece = dec.add(v)
                    raw_text += piece
                    for ev in await self._feed(parser, piece):
                        yield ev
                    if parser.stopped is not None:
                        info['reason'] = 'stop'
                        info['stop_sequence'] = parser.stopped
                        _, ack = await gen.asend('cancel')  # エンジンに止めさせ、その done からキャッシュの数を受け取る
                        if isinstance(ack, dict) and ack.get('cached_tokens') is not None:
                            info['cached_tokens'] = ack['cached_tokens']
                        break
                else:
                    info.update({k: x for k, x in v.items() if k not in ('type', 'id')})
                    piece = dec.flush()
                    raw_text += piece
                    for ev in await self._feed(parser, piece, final=True):
                        yield ev
        finally:
            await gen.aclose()
        info['prompt_tokens'] = len(ids)
        info['completion_tokens'] = n_out
        info['tool_calls'] = parser.tool_calls
        info['reasoning'] = parser.reasoning
        info['content'] = parser.content
        if self.log_raw:
            print(f"senkou_server: raw [{info.get('reason')}] prompt {len(ids)} tok: {json.dumps(raw_text, ensure_ascii=False)}", file=sys.stderr, flush=True)
        policy.check(parser.tool_calls)
        yield 'end', info

    @staticmethod
    def cache_points(ids):
        """prefix cache のスナップショットを取ってほしい位置: 最初のブロック（system）の終わりと、最後のユーザーターンの頭。
        特殊トークンの前後でトークン列は切れる（テンプレートの区切りは安定）ので、<|im_start|> の位置を使う"""
        starts = [i for i, t in enumerate(ids) if t == 248045]
        pts = []
        if len(starts) >= 2:
            pts.append(starts[1])
        if len(starts) >= 3 and starts[-2] not in pts:
            pts.append(starts[-2])
        return pts

    @staticmethod
    def sampling(body, temperature_key='temperature'):
        t = body.get(temperature_key)
        s = {'temperature': float(t) if t is not None else 0.0}
        for k in ('top_p', 'top_k', 'min_p', 'seed'):
            if body.get(k) is not None:
                s[k] = body[k]
        if s.get('top_k') is not None:
            s['top_k'] = int(s['top_k'])
        if s.get('seed') is not None:
            s['seed'] = int(s['seed']) & ((1 << 53) - 1)
        if s['temperature'] < 0:
            raise HttpError(400, 'temperature must be >= 0')
        if body.get('ignore_eos') is True:
            s['ignore_eos'] = 1
        return s

    # ---- ルーティング
    async def handle(self, req, res):
        self.http['requests'] += 1
        if self.api_key and req.path not in ('/health',):
            auth = req.headers.get('authorization', '')
            key = req.headers.get('x-api-key', '')
            if auth != f'Bearer {self.api_key}' and key != self.api_key:
                raise HttpError(401, 'invalid API key', 'authentication_error')
        routes = {('GET', '/v1/models'): self.models, ('POST', '/v1/chat/completions'): self.chat, ('POST', '/v1/responses'): self.responses,
                  ('POST', '/v1/messages'): self.messages, ('GET', '/health'): self.health, ('GET', '/metrics'): self.metrics,
                  ('GET', '/v1/health'): self.health, ('GET', '/v1/metrics'): self.metrics}
        fn = routes.get((req.method, req.path))
        if fn is None:
            if any(p == req.path for (_, p) in routes):
                raise HttpError(405, f'method {req.method} not allowed for {req.path}')
            raise HttpError(404, f'no route {req.method} {req.path}')
        await fn(req, res)

    async def models(self, req, res):
        await res.send_json(200, {'object': 'list', 'data': [{'id': self.model_name, 'object': 'model', 'created': int(self.t_start), 'owned_by': 'senkou'}]})

    async def health(self, req, res):
        try:
            st = await self.engine.query('health', timeout=5)
        except Exception as e:  # noqa: BLE001
            await res.send_json(503, {'status': 'error', 'error': str(e)})
            return
        st = {k: v for k, v in st.items() if k != 'id'}
        await res.send_json(200, {'status': 'ok', 'model': self.model_name, 'arch': self.arch, 'engine': st})

    async def metrics(self, req, res):
        try:
            m = await self.engine.query('metrics', timeout=5)
        except Exception as e:  # noqa: BLE001
            raise HttpError(503, f'engine metrics unavailable: {e}', 'api_error')
        m.pop('type', None)
        m.pop('id', None)
        m.update({f'http_{k}': v for k, v in self.http.items()})
        m['uptime_s'] = round(time.time() - self.t_start, 3)
        if req.query.get('format') == 'prom' or 'text/plain' in req.headers.get('accept', ''):
            lines = []
            for k, v in m.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    lines.append(f'# TYPE senkou_{k} gauge')
                    lines.append(f'senkou_{k} {v}')
            await res.send_bytes(200, ('\n'.join(lines) + '\n').encode(), 'text/plain; version=0.0.4')
        else:
            await res.send_json(200, m)

    # ---- OpenAI Chat Completions

    def _chat_messages(self, body):
        msgs = body.get('messages')
        if not isinstance(msgs, list) or not msgs:
            raise HttpError(400, 'messages must be a non-empty array')
        out = []
        for m in msgs:
            if not isinstance(m, dict) or 'role' not in m:
                raise HttpError(400, 'each message needs a role')
            m = dict(m)
            if m['role'] == 'developer':
                m['role'] = 'system'
            if m.get('tool_calls'):
                tcs = []
                for c in m['tool_calls']:
                    f = dict(c.get('function') or {})
                    try:
                        f['arguments'] = _args_dict(f.get('arguments'))
                    except ValueError as e:
                        raise HttpError(400, str(e))
                    tcs.append({**c, 'function': f})
                m['tool_calls'] = tcs
            if 'reasoning' in m and 'reasoning_content' not in m and isinstance(m['reasoning'], str):
                m['reasoning_content'] = m['reasoning']
            out.append(m)
        return out

    def _thinking_of(self, body):
        kw = body.get('chat_template_kwargs') or {}
        th = kw.get('enable_thinking')
        eff = body.get('reasoning_effort') or kw.get('reasoning_effort')
        if eff in ('none', 'off'):
            th, eff = False, None
        if self.arch == 'qwen3.8-125b' and eff == 'high':
            eff = 'medium'
        if self.arch == 'qwen4-35b' and eff == 'medium':
            eff = 'high'
        if th is False and self.arch == 'qwen4-35b':
            eff = None
        return th, eff

    def _max_tokens(self, body, *keys):
        for k in keys:
            if body.get(k) is not None:
                v = int(body[k])
                if v < 1:
                    raise HttpError(400, f'{k} must be >= 1')
                return v
        return self.max_tokens_default

    @staticmethod
    def _stops(v):
        if v is None:
            return []
        return [v] if isinstance(v, str) else [s for s in v if isinstance(s, str)]

    async def chat(self, req, res):
        self.http['chat'] += 1
        body = req.json()
        try:
            msgs = self._chat_messages(body)
        except HttpError:
            raise
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise HttpError(400, f'invalid messages: {e}')
        pol = tool_policy(body.get('tools') or [], body.get('tool_choice'), 'chat')
        th, eff = self._thinking_of(body)
        thinking = self.resolve_thinking(th, eff)
        text = self.render_or_400(msgs, pol.tools, thinking, eff)
        samp = self.sampling(body)
        mt = self._max_tokens(body, 'max_completion_tokens', 'max_tokens')
        stops = self._stops(body.get('stop'))
        cid = 'chatcmpl-' + uuid.uuid4().hex[:24]
        created = int(time.time())
        stream = bool(body.get('stream'))
        include_usage = bool((body.get('stream_options') or {}).get('include_usage'))
        run = contextlib.aclosing(self.run(text, thinking, pol.tools, samp, mt, stops, pol))
        if not stream:
            info = None
            async with run as it:
                async for k, v in it:
                    if k == 'end':
                        info = v
            tcs = [{'id': 'call_' + uuid.uuid4().hex[:24], 'type': 'function',
                    'function': {'name': t['name'], 'arguments': json.dumps(t['arguments'], ensure_ascii=False)}} for t in info['tool_calls']]
            msg = {'role': 'assistant', 'content': info['content'] if (info['content'] or not tcs) else None}
            if info['reasoning']:
                msg['reasoning_content'] = info['reasoning']
            if tcs:
                msg['tool_calls'] = tcs
            fr = 'tool_calls' if tcs else ('length' if info.get('reason') == 'length' else 'stop')
            await res.send_json(200, {'id': cid, 'object': 'chat.completion', 'created': created, 'model': self.model_name,
                                      'choices': [{'index': 0, 'message': msg, 'finish_reason': fr}], 'usage': self._usage(info)})
            return
        await res.start_sse()

        def chunk(delta, fr=None):
            return {'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': self.model_name,
                    'choices': [{'index': 0, 'delta': delta, 'finish_reason': fr}]}
        await res.sse(chunk({'role': 'assistant', 'content': ''}))
        ntc = 0
        info = {}
        async with run as it:
            async for k, v in it:
                if k == 'reasoning':
                    await res.sse(chunk({'reasoning_content': v}))
                elif k == 'content':
                    await res.sse(chunk({'content': v}))
                elif k == 'tool_call':
                    await res.sse(chunk({'tool_calls': [{'index': ntc, 'id': 'call_' + uuid.uuid4().hex[:24], 'type': 'function',
                                                         'function': {'name': v['name'], 'arguments': json.dumps(v['arguments'], ensure_ascii=False)}}]}))
                    ntc += 1
                elif k == 'end':
                    info = v
        fr = 'tool_calls' if ntc else ('length' if info.get('reason') == 'length' else 'stop')
        await res.sse(chunk({}, fr))
        if include_usage:
            await res.sse({'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': self.model_name, 'choices': [], 'usage': self._usage(info)})
        await res.sse('[DONE]')
        await res.end()

    @staticmethod
    def _usage(info):
        p, c = info.get('prompt_tokens', 0), info.get('completion_tokens', 0)
        return {'prompt_tokens': p, 'completion_tokens': c, 'total_tokens': p + c,
                'prompt_tokens_details': {'cached_tokens': info.get('cached_tokens', 0)}}

    # ---- OpenAI Responses
    def _responses_messages(self, body):
        msgs = []
        if body.get('instructions'):
            msgs.append({'role': 'system', 'content': body['instructions']})
        inp = body.get('input')
        if isinstance(inp, str):
            msgs.append({'role': 'user', 'content': inp})
        elif isinstance(inp, list):
            for it in inp:
                if not isinstance(it, dict):
                    raise HttpError(400, 'input items must be objects')
                t = it.get('type', 'message')
                if t == 'message' or ('role' in it and t not in ('function_call', 'function_call_output', 'reasoning')):
                    role = it.get('role', 'user')
                    msgs.append({'role': 'system' if role == 'developer' else role, 'content': _content_text(it.get('content'))})
                elif t == 'function_call':
                    tc = {'id': it.get('call_id') or it.get('id'), 'type': 'function',
                          'function': {'name': it['name'], 'arguments': _args_dict(it.get('arguments'))}}
                    if msgs and msgs[-1]['role'] == 'assistant' and 'tool_calls' in msgs[-1]:
                        msgs[-1]['tool_calls'].append(tc)
                    elif msgs and msgs[-1]['role'] == 'assistant':
                        msgs[-1]['tool_calls'] = [tc]
                    else:
                        msgs.append({'role': 'assistant', 'content': '', 'tool_calls': [tc]})
                elif t == 'function_call_output':
                    out = it.get('output')
                    msgs.append({'role': 'tool', 'tool_call_id': it.get('call_id'), 'content': out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)})
                elif t == 'reasoning':
                    msgs.append({'role': 'assistant', 'content': '', 'reasoning_content': _reasoning_item_text(it), '_pending_reasoning': True})
                else:
                    raise HttpError(400, f'unsupported input item type {t}')
        else:
            raise HttpError(400, 'input must be a string or an array')
        merged = []
        for m in msgs:  # 思考だけの項目は次の assistant に付ける
            if merged and merged[-1].get('_pending_reasoning') and m['role'] == 'assistant':
                r = merged.pop()
                m = {**m, 'reasoning_content': r['reasoning_content']}
            merged.append(m)
        for m in merged:
            m.pop('_pending_reasoning', None)
        return merged

    async def responses(self, req, res):
        self.http['responses'] += 1
        body = req.json()
        try:
            msgs = self._responses_messages(body)
        except HttpError:
            raise
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise HttpError(400, f'invalid input: {e}')
        tools = []
        if not isinstance(body.get('tools') or [], list):
            raise HttpError(400, 'tools must be an array')
        for t in body.get('tools') or []:
            if isinstance(t, dict) and t.get('type') == 'function':
                tools.append({'type': 'function', 'function': {k: t[k] for k in ('name', 'description', 'parameters', 'strict') if k in t}})
        pol = tool_policy(tools, body.get('tool_choice'), 'responses')
        rs = body.get('reasoning') or {}
        eff = rs.get('effort')
        th = None
        if eff in ('none', 'minimal'):
            th, eff = False, None
        elif eff == 'high':
            eff = 'medium' if self.arch == 'qwen3.8-125b' else 'high'
        elif eff == 'medium' and self.arch == 'qwen4-35b':
            eff = 'high'
        thinking = self.resolve_thinking(th, eff)
        text = self.render_or_400(msgs, pol.tools, thinking, eff)
        samp = self.sampling(body)
        mt = self._max_tokens(body, 'max_output_tokens')
        rid = 'resp_' + uuid.uuid4().hex[:24]
        created = int(time.time())
        stream = bool(body.get('stream'))
        run = contextlib.aclosing(self.run(text, thinking, pol.tools, samp, mt, [], pol))
        base = {'id': rid, 'object': 'response', 'created_at': created, 'model': self.model_name, 'status': 'in_progress', 'output': [],
                'tools': body.get('tools') or [], 'tool_choice': body.get('tool_choice', 'auto'), 'temperature': samp['temperature']}

        def finalize(info, output):
            st = 'incomplete' if info.get('reason') == 'length' else 'completed'
            r = {**base, 'status': st, 'output': output,
                 'usage': {'input_tokens': info.get('prompt_tokens', 0), 'output_tokens': info.get('completion_tokens', 0),
                           'total_tokens': info.get('prompt_tokens', 0) + info.get('completion_tokens', 0),
                           'input_tokens_details': {'cached_tokens': info.get('cached_tokens', 0)}}}
            if st == 'incomplete':
                r['incomplete_details'] = {'reason': 'max_output_tokens'}
            r['output_text'] = ''.join(c.get('text', '') for o in output if o['type'] == 'message' for c in o['content'])
            return r

        if not stream:
            info = None
            async with run as it:
                async for k, v in it:
                    if k == 'end':
                        info = v
            output = []
            if info['reasoning']:
                output.append({'type': 'reasoning', 'id': 'rs_' + uuid.uuid4().hex[:24], 'summary': [], 'content': [{'type': 'reasoning_text', 'text': info['reasoning']}]})
            if info['content'] or not info['tool_calls']:
                output.append({'type': 'message', 'id': 'msg_' + uuid.uuid4().hex[:24], 'status': 'completed', 'role': 'assistant',
                               'content': [{'type': 'output_text', 'text': info['content'], 'annotations': []}]})
            for t in info['tool_calls']:
                output.append({'type': 'function_call', 'id': 'fc_' + uuid.uuid4().hex[:24], 'call_id': 'call_' + uuid.uuid4().hex[:24],
                               'name': t['name'], 'arguments': json.dumps(t['arguments'], ensure_ascii=False), 'status': 'completed'})
            await res.send_json(200, finalize(info, output))
            return
        await res.start_sse()
        seq = [0]

        async def ev(typ, **kw):
            await res.sse({'type': typ, 'sequence_number': seq[0], **kw}, event=typ)
            seq[0] += 1
        await ev('response.created', response=base)
        await ev('response.in_progress', response=base)
        output = []
        cur = None  # 開いている項目: ('reasoning'|'message', 項目, 文)
        info = {}

        async def close_cur():
            nonlocal cur
            if not cur:
                return
            kind, item, txt = cur
            idx = len(output)
            if kind == 'message':
                part = {'type': 'output_text', 'text': txt, 'annotations': []}
                await ev('response.output_text.done', item_id=item['id'], output_index=idx, content_index=0, text=txt)
                await ev('response.content_part.done', item_id=item['id'], output_index=idx, content_index=0, part=part)
                item = {**item, 'status': 'completed', 'content': [part]}
            else:
                await ev('response.reasoning_text.done', item_id=item['id'], output_index=idx, content_index=0, text=txt)
                item = {**item, 'content': [{'type': 'reasoning_text', 'text': txt}]}
            await ev('response.output_item.done', output_index=idx, item=item)
            output.append(item)
            cur = None

        async with run as it:
          async for k, v in it:
            if k in ('reasoning', 'content'):
                kind = 'reasoning' if k == 'reasoning' else 'message'
                if cur and cur[0] != kind:
                    await close_cur()
                idx = len(output)
                if not cur:
                    if kind == 'message':
                        item = {'type': 'message', 'id': 'msg_' + uuid.uuid4().hex[:24], 'status': 'in_progress', 'role': 'assistant', 'content': []}
                        await ev('response.output_item.added', output_index=idx, item=item)
                        await ev('response.content_part.added', item_id=item['id'], output_index=idx, content_index=0,
                                 part={'type': 'output_text', 'text': '', 'annotations': []})
                    else:
                        item = {'type': 'reasoning', 'id': 'rs_' + uuid.uuid4().hex[:24], 'summary': []}
                        await ev('response.output_item.added', output_index=idx, item=item)
                    cur = (kind, item, '')
                kind_, item, txt = cur
                cur = (kind_, item, txt + v)
                if kind == 'message':
                    await ev('response.output_text.delta', item_id=item['id'], output_index=idx, content_index=0, delta=v)
                else:
                    await ev('response.reasoning_text.delta', item_id=item['id'], output_index=idx, content_index=0, delta=v)
            elif k == 'tool_call':
                await close_cur()
                idx = len(output)
                args = json.dumps(v['arguments'], ensure_ascii=False)
                item = {'type': 'function_call', 'id': 'fc_' + uuid.uuid4().hex[:24], 'call_id': 'call_' + uuid.uuid4().hex[:24], 'name': v['name'],
                        'arguments': '', 'status': 'in_progress'}
                await ev('response.output_item.added', output_index=idx, item=item)
                await ev('response.function_call_arguments.delta', item_id=item['id'], output_index=idx, delta=args)
                await ev('response.function_call_arguments.done', item_id=item['id'], output_index=idx, arguments=args)
                item = {**item, 'arguments': args, 'status': 'completed'}
                await ev('response.output_item.done', output_index=idx, item=item)
                output.append(item)
            elif k == 'end':
                info = v
        await close_cur()
        fin = finalize(info, output)
        await ev('response.completed' if fin['status'] == 'completed' else 'response.incomplete', response=fin)
        await res.end()

    # ---- Anthropic Messages
    def _anthropic_messages(self, body):
        msgs = []
        sys_ = body.get('system')
        if sys_:
            msgs.append({'role': 'system', 'content': sys_ if isinstance(sys_, str) else ''.join(b.get('text', '') for b in sys_ if isinstance(b, dict))})
        for m in body.get('messages') or []:
            role = m.get('role')
            if role not in ('user', 'assistant'):
                raise HttpError(400, f'unsupported role {role}')
            c = m.get('content')
            if isinstance(c, str):
                msgs.append({'role': role, 'content': c})
                continue
            if not isinstance(c, list):
                raise HttpError(400, 'content must be a string or an array of blocks')
            if role == 'assistant':
                text, reasoning, tcs = '', '', []
                for b in c:
                    t = b.get('type')
                    if t == 'text':
                        text += b.get('text', '')
                    elif t in ('thinking', 'redacted_thinking'):
                        reasoning += b.get('thinking', '')
                    elif t == 'tool_use':
                        tcs.append({'id': b.get('id'), 'type': 'function', 'function': {'name': b['name'], 'arguments': b.get('input') or {}}})
                    else:
                        raise HttpError(400, f'unsupported assistant block {t}')
                mm = {'role': 'assistant', 'content': text}
                if reasoning:
                    mm['reasoning_content'] = reasoning
                if tcs:
                    mm['tool_calls'] = tcs
                msgs.append(mm)
            else:
                text = ''
                for b in c:
                    t = b.get('type')
                    if t == 'text':
                        text += b.get('text', '')
                    elif t == 'tool_result':
                        if text:
                            msgs.append({'role': 'user', 'content': text})
                            text = ''
                        rc = b.get('content')
                        if isinstance(rc, list):
                            rc = ''.join(x.get('text', '') for x in rc if isinstance(x, dict) and x.get('type') == 'text')
                        if b.get('is_error'):
                            rc = f'Error: {rc}'
                        msgs.append({'role': 'tool', 'tool_call_id': b.get('tool_use_id'), 'content': rc if isinstance(rc, str) else json.dumps(rc, ensure_ascii=False)})
                    elif t == 'image':
                        raise HttpError(400, 'images are not supported')
                    else:
                        raise HttpError(400, f'unsupported user block {t}')
                if text:
                    msgs.append({'role': 'user', 'content': text})
        if not msgs or all(m['role'] == 'system' for m in msgs):
            raise HttpError(400, 'messages must not be empty')
        return msgs

    async def messages(self, req, res):
        self.http['messages'] += 1
        body = req.json()
        if 'max_tokens' not in body:
            raise HttpError(400, 'max_tokens is required')
        try:
            msgs = self._anthropic_messages(body)
        except HttpError:
            raise
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise HttpError(400, f'invalid messages: {e}')
        if not isinstance(body.get('tools') or [], list):
            raise HttpError(400, 'tools must be an array')
        tools = [{'type': 'function', 'function': {'name': t['name'], 'description': t.get('description', ''), 'parameters': t.get('input_schema') or {}}}
                 for t in body.get('tools') or [] if isinstance(t, dict) and 'name' in t]
        pol = tool_policy(tools, body.get('tool_choice'), 'anthropic')
        thk = body.get('thinking') or {}
        th = None
        if thk.get('type') == 'enabled':
            th = True
        elif thk.get('type') == 'disabled':
            th = False
        elif self.thinking_default is None:
            th = False  # Anthropic の既定は思考なし
        thinking = self.resolve_thinking(th)
        text = self.render_or_400(msgs, pol.tools, thinking, None)
        samp = self.sampling(body)
        mt = self._max_tokens(body, 'max_tokens')
        stops = self._stops(body.get('stop_sequences'))
        mid = 'msg_' + uuid.uuid4().hex[:24]
        stream = bool(body.get('stream'))
        run = contextlib.aclosing(self.run(text, thinking, pol.tools, samp, mt, stops, pol))

        def stop_reason(info, n_tool):
            if n_tool:
                return 'tool_use', None
            if info.get('stop_sequence'):
                return 'stop_sequence', info['stop_sequence']
            if info.get('reason') == 'length':
                return 'max_tokens', None
            return 'end_turn', None

        if not stream:
            info = None
            async with run as it:
              async for k, v in it:
                if k == 'end':
                    info = v
            content = []
            if info['reasoning']:
                content.append({'type': 'thinking', 'thinking': info['reasoning'], 'signature': ''})
            if info['content']:
                content.append({'type': 'text', 'text': info['content']})
            for t in info['tool_calls']:
                content.append({'type': 'tool_use', 'id': 'toolu_' + uuid.uuid4().hex[:24], 'name': t['name'], 'input': t['arguments']})
            sr, ss = stop_reason(info, len(info['tool_calls']))
            await res.send_json(200, {'id': mid, 'type': 'message', 'role': 'assistant', 'model': self.model_name, 'content': content,
                                      'stop_reason': sr, 'stop_sequence': ss,
                                      'usage': {'input_tokens': info.get('prompt_tokens', 0), 'output_tokens': info.get('completion_tokens', 0),
                                                'cache_read_input_tokens': info.get('cached_tokens', 0)}})
            return
        await res.start_sse()

        async def ev(typ, obj):
            await res.sse({'type': typ, **obj}, event=typ)
        await ev('message_start', {'message': {'id': mid, 'type': 'message', 'role': 'assistant', 'model': self.model_name, 'content': [],
                                               'stop_reason': None, 'stop_sequence': None, 'usage': {'input_tokens': 0, 'output_tokens': 0}}})
        await ev('ping', {})
        idx, cur, ntool, info = -1, None, 0, {}

        async def close():
            nonlocal cur
            if cur is None:
                return
            if cur == 'thinking':
                await ev('content_block_delta', {'index': idx, 'delta': {'type': 'signature_delta', 'signature': ''}})
            await ev('content_block_stop', {'index': idx})
            cur = None

        async with run as it:
          async for k, v in it:
            if k in ('reasoning', 'content'):
                kind = 'thinking' if k == 'reasoning' else 'text'
                if cur != kind:
                    await close()
                    idx += 1
                    cur = kind
                    await ev('content_block_start', {'index': idx, 'content_block': {'type': 'thinking', 'thinking': '', 'signature': ''} if kind == 'thinking'
                                                     else {'type': 'text', 'text': ''}})
                await ev('content_block_delta', {'index': idx, 'delta': {'type': 'thinking_delta', 'thinking': v} if kind == 'thinking'
                                                 else {'type': 'text_delta', 'text': v}})
            elif k == 'tool_call':
                await close()
                idx += 1
                await ev('content_block_start', {'index': idx, 'content_block': {'type': 'tool_use', 'id': 'toolu_' + uuid.uuid4().hex[:24], 'name': v['name'], 'input': {}}})
                await ev('content_block_delta', {'index': idx, 'delta': {'type': 'input_json_delta', 'partial_json': json.dumps(v['arguments'], ensure_ascii=False)}})
                await ev('content_block_stop', {'index': idx})
                ntool += 1
            elif k == 'end':
                info = v
        await close()
        sr, ss = stop_reason(info, ntool)
        await ev('message_delta', {'delta': {'stop_reason': sr, 'stop_sequence': ss},
                                   'usage': {'input_tokens': info.get('prompt_tokens', 0), 'output_tokens': info.get('completion_tokens', 0),
                                             'cache_read_input_tokens': info.get('cached_tokens', 0)}})
        await ev('message_stop', {})
        await res.end()

    # ---- 接続ごと
    async def serve_conn(self, reader, writer):
        lim = self.limits
        if self.n_conns >= lim.max_conns:  # 同時の接続数の上限: ボディを読む前に断る
            self.http['rejected_conns'] += 1
            await self._reject_and_close(reader, writer, HttpError(503, 'too many connections', 'server_error'))
            return
        self.n_conns += 1
        conn = ConnReader(reader)
        try:
            while True:
                try:
                    req = await read_request(conn, lim, self.body_budget)
                except HttpError as e:  # 枠組みの誤り: 返事をして、この接続は二度と使わない
                    self.http['errors'] += 1
                    await self._reject_and_close(reader, writer, e)
                    break
                except (asyncio.IncompleteReadError, ConnectionError, OSError):
                    break
                if req is None:
                    break
                try:
                    keep = await self._serve_one(req, conn, writer)
                finally:
                    self.body_budget.give(req.reserved)
                if not keep:
                    break
        except (ConnectionError, OSError, asyncio.CancelledError):
            pass
        finally:
            self.n_conns -= 1
            with contextlib.suppress(Exception):
                writer.close()

    async def _reject_and_close(self, reader, writer, e, linger=1.0, max_drain=1 << 16):
        """誤りを Connection: close で返し、送信側を閉じてから、届いている残りを少しだけ読み捨てて閉じる
        （読まずに閉じると未読のデータで RST になり、相手が返事を読めないことがある）"""
        try:
            await asyncio.wait_for(Response(writer, keep_alive=False).send_json(e.code, self._err_body(e, '/')), 5)
            if writer.can_write_eof():
                writer.write_eof()
            loop = asyncio.get_running_loop()
            end, got = loop.time() + linger, 0
            while got < max_drain and loop.time() < end:
                b = await asyncio.wait_for(reader.read(max_drain), end - loop.time())
                if not b:
                    break
                got += len(b)
        except (ConnectionError, OSError, asyncio.TimeoutError):
            pass
        finally:
            with contextlib.suppress(Exception):
                writer.close()

    async def _serve_one(self, req, conn, writer):
        """1 件を処理する。処理の間はクライアントの切断（EOF）を見張り、切れたらすぐ処理を取り消す（= エンジンに cancel を送る。
        待ち行列・prefill の最中や、ツール呼び出しを溜めていて何も書いていない間でも）。この接続を続けて使えるなら True"""
        res = Response(writer, keep_alive=req.keep_alive)
        task = asyncio.ensure_future(self._handle_safe(req, res))
        watch = asyncio.ensure_future(self._watch_eof(conn))
        try:
            await asyncio.wait({task, watch}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            task.cancel()
            watch.cancel()
            raise
        if not task.done():  # クライアントが先に切れた
            self.http['cancelled'] += 1
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
            return False
        watch.cancel()
        with contextlib.suppress(BaseException):
            await watch
        ok = task.result()
        return ok and req.keep_alive and not conn.eof

    @staticmethod
    async def _watch_eof(conn, cap=1 << 20):
        # 処理中に届いたバイト（パイプライン化された次の要求）は conn のバッファに溜める。溜めすぎたら読むのをやめる（TCP の背圧に任せる）
        while True:
            if len(conn.buf) >= cap:
                await asyncio.get_running_loop().create_future()
            try:
                if await conn.fill() == 0:
                    return
            except (ConnectionError, OSError):
                conn.eof = True
                return

    async def _handle_safe(self, req, res):
        """handle を呼び、例外を HTTP の誤りの返事にする。接続を続けて使えるなら True"""
        try:
            await self.handle(req, res)
            return not res.chunked or res.closed
        except HttpError as e:
            self.http['errors'] += 1
            return await self._send_err(res, e, req.path)
        except EngineError as e:
            self.http['errors'] += 1
            return await self._send_err(res, HttpError(500, str(e), 'api_error'), req.path)
        except (ConnectionError, OSError):
            self.http['cancelled'] += 1
            return False
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            self.http['errors'] += 1
            return await self._send_err(res, HttpError(500, f'{type(e).__name__}: {e}', 'api_error'), req.path)

    @staticmethod
    def _err_body(e, path):
        if path.startswith('/v1/messages'):
            return {'type': 'error', 'error': {'type': e.kind, 'message': e.msg}}
        return {'error': {'message': e.msg, 'type': e.kind, 'code': e.code}}

    async def _send_err(self, res, e, path):
        """誤りを返す（ストリームの途中なら error のイベントで閉じる）。接続を続けて使えるなら True"""
        try:
            if not res.started:
                await res.send_json(e.code, self._err_body(e, path))
                return True
            if res.chunked and not res.closed:
                if path.startswith('/v1/messages'):
                    await res.sse({'type': 'error', 'error': {'type': e.kind, 'message': e.msg}}, event='error')
                elif path.startswith('/v1/responses'):
                    await res.sse({'type': 'error', 'code': e.kind, 'message': e.msg}, event='error')
                else:
                    await res.sse({'error': {'message': e.msg, 'type': e.kind, 'code': e.code}})
                await res.end()
                return True
        except (ConnectionError, OSError):
            pass
        return False


async def amain(args):
    """エンジンの子プロセスの一生（起動の失敗・取り消し・シグナルを含む）を try/finally で囲み、必ず止めて刈り取る"""
    engine = EngineClient()
    engine.stop_grace = float(getattr(args, 'shutdown_timeout', 60))
    engine.term_wait = float(getattr(args, 'term_timeout', 10))
    loop = asyncio.get_running_loop()
    main_task = asyncio.current_task()
    stop = asyncio.Event()
    state = {'serving': False}

    def on_signal():
        stop.set()
        if not state['serving']:  # 起動の途中（エンジンの読み込み中など）: 待っているものを取り消して後始末へ
            main_task.cancel()
    sigs = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, on_signal)
            sigs.append(sig)
        except (NotImplementedError, RuntimeError, ValueError):
            pass
    try:
        if args.spawn:
            sock = args.sock or f'/tmp/senkou-serve-{os.getpid()}.sock'
            await engine.spawn(args.spawn, sock, timeout=float(getattr(args, 'engine_timeout', 600)))
        else:
            if not args.sock:
                raise SystemExit('senkou_server: --sock or an engine command after -- is required')
            await engine.connect(args.sock, timeout=float(getattr(args, 'engine_timeout', 600)))
        arch = args.arch
        if not arch:
            st = await engine.query('health', timeout=30)
            arch = st.get('arch', 'qwen3.8-125b')
        tok_dir = args.tokenizer or TOKENIZERS.get(arch) or find_tokenizer_dir(args.spawn)
        if not tok_dir:
            env = {'qwen3.8-125b': 'SENKOU_TOKENIZER_QWEN38', 'qwen4-35b': 'SENKOU_TOKENIZER_QWEN4'}.get(arch, 'SENKOU_TOKENIZER_*')
            raise SystemExit(f'senkou_server: no tokenizer.json found for {arch}; pass --tokenizer DIR or set {env}')
        tok_dir = str(tok_dir)
        t0 = time.time()
        tok = Tokenizer(tok_dir)
        print(f'senkou_server: tokenizer {tok_dir} ({len(tok.vocab)} tokens, {time.time() - t0:.1f} s), arch {arch}', file=sys.stderr, flush=True)
        th = {'on': True, 'off': False, 'auto': None}[args.thinking]
        limits = HttpLimits(max_conns=int(getattr(args, 'max_conns', 256)))
        app = App(engine, tok, arch, args.model_name or f'senkou-{arch}', args.max_tokens, args.api_key, th, limits=limits)
        app.log_raw = args.log_raw
        srv = await asyncio.start_server(app.serve_conn, args.host, args.port, limit=1 << 26)
        print(f'senkou_server: listening on http://{args.host}:{args.port}', file=sys.stderr, flush=True)
        state['serving'] = True
        async with srv:
            await stop.wait()
    except asyncio.CancelledError:
        if not stop.is_set():
            raise
    finally:
        for sig in sigs:
            with contextlib.suppress(Exception):
                loop.remove_signal_handler(sig)
        await engine.stop_child()  # 自分で起動したエンジンは止めて刈り取る（起動していなければ何もしない）
        REGEX.close()
        print('senkou_server: stopped', file=sys.stderr, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--sock', default='', help='エンジンの Unix ソケット（エンジンを起動するなら作る場所。既定は /tmp/senkou-serve-PID.sock）')
    ap.add_argument('--arch', choices=sorted(TOKENIZERS), default='', help='既定はエンジンの health から')
    ap.add_argument('--tokenizer', default='', help='tokenizer.json のあるフォルダ（既定は環境変数 SENKOU_TOKENIZER_QWEN4 / SENKOU_TOKENIZER_QWEN38、無ければエンジンの --model から推定）')
    ap.add_argument('--model-name', default='')
    ap.add_argument('--max-tokens', type=int, default=4096, help='要求に上限がないときの既定')
    ap.add_argument('--thinking', choices=['on', 'off', 'auto'], default='auto', help='要求に指定がないときの思考（auto = テンプレートの既定）')
    ap.add_argument('--api-key', default=os.environ.get('SENKOU_API_KEY', ''))
    ap.add_argument('--log-raw', action='store_true', help='生成した生の文（ツール呼び出しの解析の前）を stderr に出す')
    ap.add_argument('--max-conns', type=int, default=256, help='同時の HTTP 接続の上限（超えたら 503 で閉じる）')
    ap.add_argument('--engine-timeout', type=float, default=600, help='エンジンのソケットにつながるまで待つ秒')
    ap.add_argument('--shutdown-timeout', type=float, default=60, help='止めるとき、shutdown を送ってからエンジンの終了を待つ秒（過ぎたら SIGTERM、さらに 10 秒で SIGKILL）')
    ap.add_argument('spawn', nargs='*', help='-- の後ろにエンジンのコマンド（--serve --serve-sock はこちらで足す）')
    args = ap.parse_args()
    try:
        asyncio.run(amain(args))
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass


if __name__ == '__main__':
    main()
