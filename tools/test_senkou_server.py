#!/usr/bin/env python3
"""tools/senkou_server.py の試験（実験 0062）。GPU もエンジンも使わない: NDJSON を話す偽のエンジン（決めた文を返す）を Unix ソケットに立て、
HTTP の全エンドポイント・SSE のイベントの順・ツール呼び出しの解析と型合わせ・停止文字列・切断時の cancel・エラーの形を確かめる。

  python3 tools/test_senkou_server.py            # 標準ライブラリだけ
  SENKOU_TOKENIZER_QWEN38=DIR SENKOU_TOKENIZER_QWEN4=DIR python3 tools/test_senkou_server.py   # tokenizer.json のある場所を渡すとトークナイザの試験も走る
  # transformers の入った Python で走らせると、トークナイザとテンプレートを HF とも照合する
"""
import asyncio
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import senkou_server as U  # noqa: E402

TOK_DIR = U.TOKENIZERS['qwen3.8-125b']
HAVE_TOK = TOK_DIR is not None and (TOK_DIR / 'tokenizer.json').exists()
_TOK = None


def tok():
    global _TOK
    if _TOK is None:
        _TOK = U.Tokenizer(TOK_DIR)
    return _TOK


# ============================================================================ 偽のエンジン
class FakeEngine:
    """submit ごとに self.script から 1 つ取り、トークンにして 3 個ずつ返す。cancel を受けたら止めて done(cancel)"""

    def __init__(self, path):
        self.path = path
        self.script = []
        self.submits = []
        self.cancels = []
        self.delay = 0.0
        self.ctrl_delay = {}            # op -> 返事を遅らせる秒
        self.late_after_cancel = False  # cancel の後にも遅れたトークンと done を送る（捨てられるはず）
        self.server = None

    async def start(self):
        self.server = await asyncio.start_unix_server(self._conn, self.path)

    async def _conn(self, reader, writer):
        tasks = {}

        def send(obj):
            writer.write((json.dumps(obj) + '\n').encode())

        async def gen(rid, text, max_tokens):
            ids = tok().encode(text) if text else []
            reason = 'stop'
            if len(ids) > max_tokens:
                ids, reason = ids[:max_tokens], 'length'
            sent = 0
            try:
                for i in range(0, len(ids), 3):
                    await asyncio.sleep(self.delay)
                    send({'type': 'token', 'id': rid, 'ids': ids[i:i + 3]})
                    sent += len(ids[i:i + 3])
                    await writer.drain()
                send({'type': 'done', 'id': rid, 'reason': reason, 'prompt_tokens': 10, 'cached_tokens': 4, 'completion_tokens': sent})
            except asyncio.CancelledError:
                if self.late_after_cancel:
                    send({'type': 'token', 'id': rid, 'ids': ids[sent:sent + 1] or [0]})
                send({'type': 'done', 'id': rid, 'reason': 'cancel', 'prompt_tokens': 10, 'cached_tokens': 4, 'completion_tokens': sent})
            await writer.drain()

        async def hold(rid):  # 待ち行列・prefill の最中: cancel まで何も送らない
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                send({'type': 'done', 'id': rid, 'reason': 'cancel', 'prompt_tokens': 0, 'completion_tokens': 0})
                await writer.drain()

        async def reply(obj, delay):
            await asyncio.sleep(delay)
            send(obj)
            await writer.drain()

        while True:
            line = await reader.readline()
            if not line:
                break
            m = json.loads(line)
            op = m.get('op')
            if op == 'submit':
                self.submits.append(m)
                text = self.script.pop(0) if self.script else 'ok'
                if text == '__ERROR__':
                    send({'type': 'error', 'id': m['id'], 'message': 'boom'})
                    continue
                if text == '__HOLD__':
                    tasks[m['id']] = asyncio.get_running_loop().create_task(hold(m['id']))
                    continue
                tasks[m['id']] = asyncio.get_running_loop().create_task(gen(m['id'], text, m.get('max_tokens', 256)))
            elif op == 'cancel':
                self.cancels.append(m['id'])
                t = tasks.get(m['id'])
                if t and not t.done():
                    t.cancel()
            elif op in ('health', 'metrics'):  # 新しい serve.hpp と同じく、要求の id を返事に付ける
                obj = ({'type': 'status', 'ok': True, 'active_slots': 0, 'queue_depth': 0, 'max_batch': 4, 'ctx': 16384, 'arch': 'qwen3.8-125b'} if op == 'health'
                       else {'type': 'metrics', 'active_slots': 0, 'prefix_ram_hits': 3, 'prefix_ssd_hits': 1, 'decode_tok_s': 99.5})
                if 'id' in m:
                    obj['id'] = m['id']
                if self.ctrl_delay.get(op):
                    asyncio.get_running_loop().create_task(reply(obj, self.ctrl_delay[op]))
                else:
                    send(obj)
            await writer.drain()


class Harness:
    """別スレッドの asyncio ループで偽のエンジンと HTTP サーバーを動かす"""

    def __init__(self):
        self.tmp = tempfile.mkdtemp(prefix='senkousrv-')
        self.sock = os.path.join(self.tmp, 'e.sock')
        self.loop = asyncio.new_event_loop()
        self.engine = FakeEngine(self.sock)
        self.ready = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()
        self.ready.wait(60)

    def _run(self):
        asyncio.set_event_loop(self.loop)

        async def boot():
            await self.engine.start()
            self.client = U.EngineClient()
            await self.client.connect(self.sock, timeout=5)
            self.app = U.App(self.client, tok(), 'qwen3.8-125b', 'senkou-test', max_tokens_default=512)
            self.http = await asyncio.start_server(self.app.serve_conn, '127.0.0.1', 0)
            self.port = self.http.sockets[0].getsockname()[1]
            self.ready.set()
        self.loop.run_until_complete(boot())
        self.loop.run_forever()

    def close(self):
        async def stop():
            self.http.close()
            self.engine.server.close()
            if self.client.writer is not None:
                self.client.writer.close()
            cur = asyncio.current_task()
            for t in asyncio.all_tasks():
                if t is not cur:
                    t.cancel()
        asyncio.run_coroutine_threadsafe(stop(), self.loop).result(5)
        time.sleep(0.1)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.th.join(5)
        if not self.th.is_alive():
            self.loop.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, coro, timeout=30):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    def raw(self, data, wait=3.0):
        """生のバイトを送り、閉じられるか wait 秒たつまで読む。(受けたバイト, 閉じられたか)"""
        s = socket.create_connection(('127.0.0.1', self.port), timeout=wait)
        s.sendall(data)
        out, closed = b'', False
        try:
            while True:
                b = s.recv(65536)
                if not b:
                    closed = True
                    break
                out += b
        except socket.timeout:
            pass
        except ConnectionResetError:
            closed = True
        s.close()
        return out, closed

    def req(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=30)
        c.request(method, path, body=json.dumps(body) if body is not None else None, headers={'Content-Type': 'application/json', **(headers or {})})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, r.getheader('Content-Type', ''), data

    def sse(self, path, body):
        st, ct, data = self.req('POST', path, body)
        assert st == 200, (st, data)
        assert ct.startswith('text/event-stream'), ct
        events = []
        for block in data.decode().split('\n\n'):
            if not block.strip():
                continue
            ev, dat = None, None
            for line in block.split('\n'):
                if line.startswith('event: '):
                    ev = line[7:]
                elif line.startswith('data: '):
                    dat = line[6:]
            events.append((ev, dat if dat == '[DONE]' else json.loads(dat)))
        return events


WEATHER_TOOL = {'type': 'function', 'function': {'name': 'get_weather', 'description': 'weather', 'parameters': {
    'type': 'object', 'properties': {
        'city': {'type': 'string'},
        'days': {'anyOf': [{'type': 'integer'}, {'type': 'null'}]},
        'units': {'type': 'string', 'enum': ['c', 'f']},
        'detail': {'type': 'boolean'},
        'tags': {'type': 'array', 'items': {'type': 'string'}},
        'when': {'oneOf': [{'type': 'number'}, {'type': 'string', 'format': 'date'}]},
    }, 'required': ['city']}}}
TOOL_OUT = ('天気を調べる。\n</think>\n\n調べます。\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\n東京\n</parameter>\n<parameter=days>\n3\n</parameter>\n'
            '<parameter=units>\nc\n</parameter>\n<parameter=detail>\ntrue\n</parameter>\n<parameter=tags>\n["a", "b"]\n</parameter>\n'
            '<parameter=when>\n2026-12-05\n</parameter>\n</function>\n</tool_call>')


# ============================================================================ 部品の試験（エンジンなし）
class TestCoerce(unittest.TestCase):
    def test_scalars(self):
        self.assertEqual(U.coerce('3', {'type': 'integer'}), 3)
        self.assertEqual(U.coerce('3.0', {'type': 'integer'}), 3)
        self.assertEqual(U.coerce('2.5', {'type': 'number'}), 2.5)
        self.assertEqual(U.coerce('True', {'type': 'boolean'}), True)
        self.assertEqual(U.coerce('007', {'type': 'string'}), '007')
        self.assertEqual(U.coerce('abc', {'type': 'integer'}), 'abc')  # 合わせられないものはそのまま

    def test_anyof_oneof(self):
        s = {'anyOf': [{'type': 'integer'}, {'type': 'null'}]}
        self.assertEqual(U.coerce('5', s), 5)
        self.assertIsNone(U.coerce('null', s))
        s2 = {'anyOf': [{'type': 'string'}, {'type': 'number'}]}
        self.assertEqual(U.coerce('42', s2), 42)       # 数に読めるなら数
        self.assertEqual(U.coerce('hello', s2), 'hello')
        s3 = {'oneOf': [{'type': 'number'}, {'type': 'string', 'format': 'date'}]}
        self.assertEqual(U.coerce('2026-12-05', s3), '2026-12-05')
        self.assertEqual(U.coerce('1.5', s3), 1.5)
        s4 = {'anyOf': [{'type': 'string', 'enum': ['1', '2']}, {'type': 'integer'}]}
        self.assertEqual(U.coerce('1', s4), '1')       # enum の文字列が指している値は文字列のまま
        self.assertEqual(U.coerce('7', s4), 7)

    def test_nested(self):
        s = {'type': 'object', 'properties': {
            'items': {'type': 'array', 'items': {'type': 'object', 'properties': {'n': {'type': 'integer'}, 'v': {'anyOf': [{'type': 'number'}, {'type': 'null'}]}}}},
            'meta': {'anyOf': [{'type': 'null'}, {'type': 'object', 'properties': {'k': {'type': 'boolean'}}}]}}}
        raw = '{"items": [{"n": "1", "v": "2.5"}, {"n": 2.0, "v": null}], "meta": {"k": "false"}}'
        self.assertEqual(U.coerce(raw, s), {'items': [{'n': 1, 'v': 2.5}, {'n': 2, 'v': None}], 'meta': {'k': False}})

    def test_ref_allof(self):
        s = {'type': 'object', '$defs': {'P': {'type': 'object', 'properties': {'x': {'type': 'integer'}}}},
             'properties': {'p': {'$ref': '#/$defs/P'}, 'q': {'allOf': [{'type': 'object', 'properties': {'a': {'type': 'number'}}}, {'properties': {'b': {'type': 'boolean'}}}]}}}
        self.assertEqual(U.coerce('{"p": {"x": "4"}, "q": {"a": "1", "b": "true"}}', s), {'p': {'x': 4}, 'q': {'a': 1, 'b': True}})

    def test_parse_tool_call(self):
        tc = U.parse_tool_call(TOOL_OUT.split('<tool_call>')[1].split('</tool_call>')[0], [WEATHER_TOOL])
        self.assertEqual(tc, {'name': 'get_weather', 'arguments': {'city': '東京', 'days': 3, 'units': 'c', 'detail': True, 'tags': ['a', 'b'], 'when': '2026-12-05'}})
        # 宣言のない関数・引数: JSON に読めるなら読む
        tc2 = U.parse_tool_call('<function=other>\n<parameter=n>\n12\n</parameter>\n<parameter=s>\nhi there\n</parameter>\n</function>', [])
        self.assertEqual(tc2, {'name': 'other', 'arguments': {'n': 12, 's': 'hi there'}})


class TestParser(unittest.TestCase):
    def run_parser(self, text, chunks, thinking=True, stops=()):
        p = U.Parser(thinking, [WEATHER_TOOL], stops)
        ev = []
        for c in chunks:
            ev += p.feed(c)
        ev += p.feed('', final=True)
        return p, ev

    def test_stream_equals_whole(self):
        whole, ev1 = self.run_parser(TOOL_OUT, [TOOL_OUT])
        for step in (1, 2, 5, 11):
            p, ev = self.run_parser(TOOL_OUT, [TOOL_OUT[i:i + step] for i in range(0, len(TOOL_OUT), step)])
            self.assertEqual(p.reasoning, whole.reasoning)
            self.assertEqual(p.content, whole.content)
            self.assertEqual(p.tool_calls, whole.tool_calls)
            self.assertEqual([k for k, _ in ev if k == 'tool_call'], ['tool_call'])
        self.assertEqual(whole.reasoning, '天気を調べる。')
        self.assertEqual(whole.content, '調べます。')
        self.assertEqual(len(whole.tool_calls), 1)

    def test_stop_and_partial_tags(self):
        p, _ = self.run_parser('', ['abc</th', 'ink>\n\nhello END world'], stops=['END'])
        self.assertEqual(p.reasoning, 'abc')
        self.assertEqual(p.content, 'hello ')
        self.assertEqual(p.stopped, 'END')
        p2, _ = self.run_parser('', ['answer <tool_c', 'all> broken'], thinking=False)  # 閉じないツール呼び出しは本文に戻す
        self.assertIn('broken', p2.content)
        self.assertEqual(p2.tool_calls, [])

    def test_multiple_calls(self):
        s = '</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nA\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nB\n</parameter>\n</function>\n</tool_call>'
        p, _ = self.run_parser(s, [s[i:i + 4] for i in range(0, len(s), 4)])
        self.assertEqual([t['arguments']['city'] for t in p.tool_calls], ['A', 'B'])
        self.assertEqual(p.content, '')


@unittest.skipUnless(HAVE_TOK, 'tokenizer.json not found')
class TestTokenizer(unittest.TestCase):
    def test_roundtrip(self):
        for s in ['こんにちは、世界！ Hello  world\n\n  x', "it's  don't  I'LL 12345 ×", '<|im_start|>user\nhi<|im_end|>\n', '😀👍🏽 \t\r\n end   ']:
            self.assertEqual(tok().decode(tok().encode(s)), s)

    def test_specials(self):
        ids = tok().encode('<|im_start|>assistant\n<think>\n')
        self.assertEqual(ids[0], 248045)
        self.assertIn(248068, ids)
        self.assertNotIn(248045, tok().encode('<|im_start|>', allow_special=False))

    def test_stream_decoder(self):
        ids = tok().encode('日本語の文と絵文字😀です')
        d = U.StreamDecoder(tok())
        out = ''.join(d.add([i]) for i in ids) + d.flush()
        self.assertEqual(out, '日本語の文と絵文字😀です')

    def test_hf_reference(self):
        try:
            from transformers import AutoTokenizer
        except Exception:  # noqa: BLE001
            self.skipTest('transformers not available (run with a Python that has transformers to compare against HF)')
        for arch, render in (('qwen3.8-125b', U.render_qwen38), ('qwen4-35b', U.render_qwen4)):
            if U.TOKENIZERS[arch] is None:
                continue
            hf = AutoTokenizer.from_pretrained(str(U.TOKENIZERS[arch]))
            mine = U.Tokenizer(U.TOKENIZERS[arch])
            for s in ["Hello world!  It's   a test\r\n\n  ok's 123456 ×÷ é", '日本語の文章です。　全角スペース', 'emoji 😀👍🏽 👨‍👩‍👧', open(__file__, encoding='utf-8').read()[:4000]]:
                self.assertEqual(mine.encode(s), hf.encode(s, add_special_tokens=False), (arch, s[:40]))
            convs = [[{'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': 'q'}],
                     [{'role': 'user', 'content': 'w'}, {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'get_weather', 'arguments': {'city': 'T'}}}]},
                      {'role': 'tool', 'tool_call_id': 'c1', 'content': 'sunny'}]]
            for c in convs:
                for tools in (None, [WEATHER_TOOL]):
                    for kw in ({}, {'enable_thinking': False}):
                        ref = hf.apply_chat_template(c, tools=tools, tokenize=False, add_generation_prompt=True, **kw)
                        self.assertEqual(render(c, tools, enable_thinking=kw.get('enable_thinking')), ref, (arch, kw))


# ============================================================================ HTTP（偽のエンジン）
@unittest.skipUnless(HAVE_TOK, 'tokenizer.json not found')
class TestHttp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = Harness()

    @classmethod
    def tearDownClass(cls):
        cls.h.close()

    def setUp(self):
        self.h.engine.script.clear()
        self.h.engine.delay = 0.0

    def test_models_health_metrics(self):
        st, _, d = self.h.req('GET', '/v1/models')
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(d)['data'][0]['id'], 'senkou-test')
        st, _, d = self.h.req('GET', '/health')
        self.assertEqual((st, json.loads(d)['status']), (200, 'ok'))
        st, _, d = self.h.req('GET', '/metrics')
        m = json.loads(d)
        self.assertEqual(m['prefix_ram_hits'], 3)
        self.assertIn('http_requests', m)
        st, ct, d = self.h.req('GET', '/metrics?format=prom')
        self.assertTrue(ct.startswith('text/plain'))
        self.assertIn('senkou_prefix_ssd_hits 1', d.decode())
        self.assertIn('# TYPE senkou_decode_tok_s gauge', d.decode())

    def test_chat_nonstream(self):
        self.h.engine.script.append('まず考える。\n</think>\n\n答えは 42 です。')
        st, _, d = self.h.req('POST', '/v1/chat/completions', {'model': 'x', 'messages': [{'role': 'user', 'content': '答えは？'}], 'max_tokens': 64})
        self.assertEqual(st, 200)
        r = json.loads(d)
        self.assertEqual(r['object'], 'chat.completion')
        msg = r['choices'][0]['message']
        self.assertEqual(msg['content'], '答えは 42 です。')
        self.assertEqual(msg['reasoning_content'], 'まず考える。')
        self.assertEqual(r['choices'][0]['finish_reason'], 'stop')
        self.assertEqual(r['usage']['prompt_tokens_details']['cached_tokens'], 4)
        # エンジンへ送ったトークン列 = テンプレート → トークナイザ
        sub = self.h.engine.submits[-1]
        self.assertEqual(sub['prompt'], tok().encode(U.render_qwen38([{'role': 'user', 'content': '答えは？'}])))
        self.assertEqual(sub['max_tokens'], 64)
        self.assertEqual(sub['temperature'], 0.0)
        self.assertEqual(sub['stop'], [248044, 248046])
        # Qwen3.8 の思考ありは reasoning effort の system ブロックが付く: その終わり（user の <|im_start|>）でスナップショットを頼む
        self.assertEqual(sub['cache_at'], [sub['prompt'].index(248045, 1)])

    def test_chat_sampling_params_and_think_off(self):
        self.h.engine.script.append('plain answer')
        st, _, d = self.h.req('POST', '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'q'}], 'temperature': 0.7, 'top_p': 0.9, 'top_k': 20,
                                                               'min_p': 0.05, 'seed': 7, 'chat_template_kwargs': {'enable_thinking': False}})
        self.assertEqual(st, 200)
        r = json.loads(d)
        self.assertEqual(r['choices'][0]['message']['content'], 'plain answer')
        self.assertNotIn('reasoning_content', r['choices'][0]['message'])
        sub = self.h.engine.submits[-1]
        self.assertEqual((sub['temperature'], sub['top_p'], sub['top_k'], sub['min_p'], sub['seed']), (0.7, 0.9, 20, 0.05, 7))
        self.assertTrue(tok().decode(sub['prompt']).endswith('<think>\n\n</think>\n\n'))

    def test_chat_stream(self):
        self.h.engine.script.append('考え。\n</think>\n\nこんにちは、世界。')
        ev = self.h.sse('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'hi'}], 'stream': True, 'stream_options': {'include_usage': True}})
        self.assertEqual(ev[-1], (None, '[DONE]'))
        chunks = [e[1] for e in ev[:-1]]
        self.assertEqual(chunks[0]['choices'][0]['delta']['role'], 'assistant')
        content = ''.join(c['choices'][0]['delta'].get('content') or '' for c in chunks if c['choices'])
        reasoning = ''.join(c['choices'][0]['delta'].get('reasoning_content') or '' for c in chunks if c['choices'])
        self.assertEqual((reasoning, content), ('考え。', 'こんにちは、世界。'))
        fin = [c for c in chunks if c['choices'] and c['choices'][0]['finish_reason']]
        self.assertEqual(fin[0]['choices'][0]['finish_reason'], 'stop')
        self.assertIn('usage', chunks[-1])

    def test_chat_tools(self):
        self.h.engine.script.append(TOOL_OUT)
        body = {'messages': [{'role': 'user', 'content': '東京の天気'}], 'tools': [WEATHER_TOOL], 'tool_choice': 'auto'}
        st, _, d = self.h.req('POST', '/v1/chat/completions', body)
        r = json.loads(d)
        self.assertEqual(r['choices'][0]['finish_reason'], 'tool_calls')
        tc = r['choices'][0]['message']['tool_calls'][0]
        self.assertEqual(tc['function']['name'], 'get_weather')
        self.assertEqual(json.loads(tc['function']['arguments']), {'city': '東京', 'days': 3, 'units': 'c', 'detail': True, 'tags': ['a', 'b'], 'when': '2026-12-05'})
        self.assertIn('# Tools', tok().decode(self.h.engine.submits[-1]['prompt']))
        # stream でも同じ
        self.h.engine.script.append(TOOL_OUT)
        ev = self.h.sse('/v1/chat/completions', {**body, 'stream': True})
        tcs = [c['choices'][0]['delta']['tool_calls'] for _, c in ev[:-1] if c['choices'] and 'tool_calls' in c['choices'][0]['delta']]
        self.assertEqual(len(tcs), 1)
        self.assertEqual(json.loads(tcs[0][0]['function']['arguments'])['days'], 3)
        # 往復: ツールの結果を返す会話がテンプレートに通る
        self.h.engine.script.append('</think>\n\n晴れです。')
        msgs = [{'role': 'user', 'content': '東京の天気'}, {'role': 'assistant', 'content': None, 'tool_calls': [tc]}, {'role': 'tool', 'tool_call_id': tc['id'], 'content': '晴れ'}]
        st, _, d = self.h.req('POST', '/v1/chat/completions', {'messages': msgs, 'tools': [WEATHER_TOOL]})
        self.assertEqual(json.loads(d)['choices'][0]['message']['content'], '晴れです。')
        self.assertIn('<tool_response>\n晴れ\n</tool_response>', tok().decode(self.h.engine.submits[-1]['prompt']))
        # tool_choice none はツールを渡さない
        self.h.engine.script.append('</think>\n\nno tools')
        self.h.req('POST', '/v1/chat/completions', {**body, 'tool_choice': 'none'})
        self.assertNotIn('# Tools', tok().decode(self.h.engine.submits[-1]['prompt']))

    def test_chat_stop_sequence_cancels_engine(self):
        self.h.engine.script.append('</think>\n\none two STOP three four five six seven eight nine ten')
        self.h.engine.delay = 0.01
        n0 = len(self.h.engine.cancels)
        st, _, d = self.h.req('POST', '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'count'}], 'stop': ['STOP']})
        r = json.loads(d)
        self.assertEqual(r['choices'][0]['message']['content'], 'one two ')
        self.assertEqual(r['choices'][0]['finish_reason'], 'stop')
        time.sleep(0.2)
        self.assertEqual(len(self.h.engine.cancels), n0 + 1)

    def test_length(self):
        self.h.engine.script.append('</think>\n\n' + 'あ' * 50)
        st, _, d = self.h.req('POST', '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'x'}], 'max_tokens': 8})
        self.assertEqual(json.loads(d)['choices'][0]['finish_reason'], 'length')

    def test_responses(self):
        self.h.engine.script.append('考える\n</think>\n\n結果です')
        st, _, d = self.h.req('POST', '/v1/responses', {'model': 'x', 'input': 'こんにちは', 'instructions': '丁寧に', 'max_output_tokens': 100})
        r = json.loads(d)
        self.assertEqual((r['object'], r['status']), ('response', 'completed'))
        self.assertEqual([o['type'] for o in r['output']], ['reasoning', 'message'])
        self.assertEqual(r['output_text'], '結果です')
        sub = self.h.engine.submits[-1]
        p = tok().decode(sub['prompt'])
        self.assertIn('丁寧に', p)
        # system の終わり（= user の <|im_start|> の位置）でもスナップショットを頼む
        self.assertEqual(sub['cache_at'], [sub['prompt'].index(248045, 1)])
        # stream の順
        self.h.engine.script.append('考える\n</think>\n\n結果です')
        ev = self.h.sse('/v1/responses', {'input': [{'role': 'user', 'content': [{'type': 'input_text', 'text': 'hi'}]}], 'stream': True})
        types = [e for e, _ in ev]
        self.assertEqual(types[:2], ['response.created', 'response.in_progress'])
        self.assertEqual(types[-1], 'response.completed')
        self.assertIn('response.output_text.delta', types)
        self.assertLess(types.index('response.content_part.added'), types.index('response.output_text.delta'))
        self.assertLess(types.index('response.output_text.done'), types.index('response.output_item.done', types.index('response.output_text.done')))
        seqs = [d['sequence_number'] for _, d in ev]
        self.assertEqual(seqs, list(range(len(seqs))))
        self.assertEqual(ev[-1][1]['response']['output_text'], '結果です')

    def test_responses_function_tools(self):
        tool = {'type': 'function', 'name': 'get_weather', 'parameters': WEATHER_TOOL['function']['parameters']}
        self.h.engine.script.append(TOOL_OUT)
        st, _, d = self.h.req('POST', '/v1/responses', {'input': '天気', 'tools': [tool]})
        r = json.loads(d)
        fc = [o for o in r['output'] if o['type'] == 'function_call'][0]
        self.assertEqual(json.loads(fc['arguments'])['detail'], True)
        # 結果を返す
        self.h.engine.script.append('</think>\n\n晴れ')
        inp = [{'role': 'user', 'content': '天気'}, {'type': 'function_call', 'call_id': fc['call_id'], 'name': fc['name'], 'arguments': fc['arguments']},
               {'type': 'function_call_output', 'call_id': fc['call_id'], 'output': '晴れ'}]
        st, _, d = self.h.req('POST', '/v1/responses', {'input': inp, 'tools': [tool]})
        self.assertEqual(json.loads(d)['output_text'], '晴れ')
        self.assertIn('<tool_response>\n晴れ\n</tool_response>', tok().decode(self.h.engine.submits[-1]['prompt']))
        # stream の関数呼び出しのイベント
        self.h.engine.script.append(TOOL_OUT)
        ev = self.h.sse('/v1/responses', {'input': '天気', 'tools': [tool], 'stream': True})
        types = [e for e, _ in ev]
        self.assertIn('response.function_call_arguments.done', types)
        self.assertEqual(types[-1], 'response.completed')

    def test_messages(self):
        self.h.engine.script.append('こんにちは。')
        st, _, d = self.h.req('POST', '/v1/messages', {'model': 'x', 'max_tokens': 100, 'system': 'be brief', 'messages': [{'role': 'user', 'content': 'hi'}]})
        r = json.loads(d)
        self.assertEqual((r['type'], r['role'], r['stop_reason']), ('message', 'assistant', 'end_turn'))
        self.assertEqual(r['content'], [{'type': 'text', 'text': 'こんにちは。'}])
        self.assertTrue(tok().decode(self.h.engine.submits[-1]['prompt']).endswith('<think>\n\n</think>\n\n'))  # 既定は思考なし
        # thinking あり + stream の順
        self.h.engine.script.append('考え中\n</think>\n\n答え')
        ev = self.h.sse('/v1/messages', {'max_tokens': 100, 'thinking': {'type': 'enabled', 'budget_tokens': 1000}, 'stream': True, 'messages': [{'role': 'user', 'content': 'q'}]})
        types = [e for e, _ in ev]
        self.assertEqual(types[0], 'message_start')
        self.assertEqual(types[-2:], ['message_delta', 'message_stop'])
        starts = [d['content_block']['type'] for e, d in ev if e == 'content_block_start']
        self.assertEqual(starts, ['thinking', 'text'])
        for e, d in ev:  # 各ブロックは start → delta → stop
            self.assertEqual(e, d['type'])
        idx_seq = [(e, d.get('index')) for e, d in ev if e.startswith('content_block')]
        self.assertEqual(idx_seq[0], ('content_block_start', 0))
        self.assertIn(('content_block_stop', 0), idx_seq)
        self.assertEqual(idx_seq[-1], ('content_block_stop', 1))
        text = ''.join(d['delta'].get('text', '') for e, d in ev if e == 'content_block_delta')
        think = ''.join(d['delta'].get('thinking', '') for e, d in ev if e == 'content_block_delta')
        self.assertEqual((think, text), ('考え中', '答え'))

    def test_messages_tools(self):
        tool = {'name': 'get_weather', 'description': 'w', 'input_schema': WEATHER_TOOL['function']['parameters']}
        self.h.engine.script.append(TOOL_OUT.split('</think>\n\n', 1)[1])
        st, _, d = self.h.req('POST', '/v1/messages', {'max_tokens': 200, 'tools': [tool], 'messages': [{'role': 'user', 'content': '天気'}]})
        r = json.loads(d)
        self.assertEqual(r['stop_reason'], 'tool_use')
        tu = [c for c in r['content'] if c['type'] == 'tool_use'][0]
        self.assertEqual(tu['input']['days'], 3)
        self.assertEqual(r['content'][0], {'type': 'text', 'text': '調べます。'})
        # tool_result を返す
        self.h.engine.script.append('晴れです')
        msgs = [{'role': 'user', 'content': '天気'}, {'role': 'assistant', 'content': r['content']},
                {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': tu['id'], 'content': [{'type': 'text', 'text': '晴れ'}]}]}]
        st, _, d = self.h.req('POST', '/v1/messages', {'max_tokens': 200, 'tools': [tool], 'messages': msgs})
        self.assertEqual(json.loads(d)['content'][0]['text'], '晴れです')
        p = tok().decode(self.h.engine.submits[-1]['prompt'])
        self.assertIn('<tool_response>\n晴れ\n</tool_response>', p)
        self.assertIn('<parameter=city>\n東京\n</parameter>', p)
        # stream の tool_use
        self.h.engine.script.append(TOOL_OUT.split('</think>\n\n', 1)[1])
        ev = self.h.sse('/v1/messages', {'max_tokens': 200, 'tools': [tool], 'stream': True, 'messages': [{'role': 'user', 'content': '天気'}]})
        js = ''.join(d['delta']['partial_json'] for e, d in ev if e == 'content_block_delta' and d['delta']['type'] == 'input_json_delta')
        self.assertEqual(json.loads(js)['units'], 'c')
        self.assertEqual([d for e, d in ev if e == 'message_delta'][0]['delta']['stop_reason'], 'tool_use')

    def test_messages_stop_sequences(self):
        self.h.engine.script.append('alpha beta ### gamma')
        st, _, d = self.h.req('POST', '/v1/messages', {'max_tokens': 50, 'stop_sequences': ['###'], 'messages': [{'role': 'user', 'content': 'x'}]})
        r = json.loads(d)
        self.assertEqual((r['stop_reason'], r['stop_sequence']), ('stop_sequence', '###'))
        self.assertEqual(r['content'][0]['text'], 'alpha beta ')

    def test_errors(self):
        st, _, d = self.h.req('POST', '/v1/chat/completions', None)
        self.assertEqual(st, 400)
        c = http.client.HTTPConnection('127.0.0.1', self.h.port, timeout=10)
        c.request('POST', '/v1/chat/completions', body=b'{bad json', headers={'Content-Type': 'application/json'})
        r = c.getresponse()
        self.assertEqual(r.status, 400)
        self.assertIn('error', json.loads(r.read()))
        c.close()
        st, _, d = self.h.req('POST', '/v1/messages', {'messages': [{'role': 'user', 'content': 'x'}]})
        self.assertEqual(st, 400)
        e = json.loads(d)
        self.assertEqual((e['type'], e['error']['type']), ('error', 'invalid_request_error'))
        st, _, _ = self.h.req('GET', '/v1/nothing')
        self.assertEqual(st, 404)
        st, _, _ = self.h.req('GET', '/v1/chat/completions')
        self.assertEqual(st, 405)
        st, _, d = self.h.req('POST', '/v1/chat/completions', {'messages': []})
        self.assertEqual(st, 400)
        st, _, d = self.h.req('POST', '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'x'}], 'temperature': -1})
        self.assertEqual(st, 400)
        self.h.engine.script.append('__ERROR__')
        st, _, d = self.h.req('POST', '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'x'}]})
        self.assertEqual(st, 500)
        self.assertIn('boom', json.loads(d)['error']['message'])

    def test_disconnect_cancels(self):
        self.h.engine.script.append('</think>\n\n' + 'word ' * 400)
        self.h.engine.delay = 0.02
        n0 = len(self.h.engine.cancels)
        c = http.client.HTTPConnection('127.0.0.1', self.h.port, timeout=10)
        c.request('POST', '/v1/chat/completions', body=json.dumps({'messages': [{'role': 'user', 'content': 'x'}], 'stream': True}), headers={'Content-Type': 'application/json'})
        r = c.getresponse()
        r.read1(200)
        c.sock.close()
        c.close()
        t0 = time.time()
        while len(self.h.engine.cancels) == n0 and time.time() - t0 < 5:
            time.sleep(0.05)
        self.assertEqual(len(self.h.engine.cancels), n0 + 1)

    def test_concurrent(self):
        for i in range(4):
            self.h.engine.script.append(f'</think>\n\nanswer {i}')
        self.h.engine.delay = 0.01
        out = []

        def one():
            st, _, d = self.h.req('POST', '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'x'}]})
            out.append(json.loads(d)['choices'][0]['message']['content'])
        ths = [threading.Thread(target=one) for _ in range(4)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        self.assertEqual(sorted(out), [f'answer {i}' for i in range(4)])



# ============================================================================ Codex レビュー（a9422df..b765ed9）の 14 件の回帰試験
def _status(out):
    return int(out.split(b' ', 2)[1]) if out.startswith(b'HTTP/1.1 ') else None


def _chat_req(body, extra_headers=b''):
    b = json.dumps(body).encode()
    return b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n' + extra_headers + b'Content-Length: ' + str(len(b)).encode() + b'\r\n\r\n' + b


class FakeTok:
    """1 バイト = 1 トークンの偽のトークナイザ（tokenizer.json のいらない App.run の試験用）"""
    id2tok, special = {}, set()

    def encode(self, text):
        return list(text.encode('utf-8'))

    def token_bytes(self, i):
        return bytes([i])


class ScriptEngine:
    """App.run の試験用の偽のエンジン（ソケットなし）: 決めた文を n バイトずつ返す。asend('cancel') に done を返す"""

    def __init__(self, text, step=4, delay=0.0, cached=7):
        self.text, self.step, self.delay, self.cached = text, step, delay, cached
        self.cancelled = 0

    async def generate(self, ids, max_tokens, samp, stop_ids, cache_at=()):
        b = self.text.encode()[:max_tokens]
        sent = 0
        for i in range(0, len(b), self.step):
            await asyncio.sleep(self.delay)
            sent += len(b[i:i + self.step])
            cmd = yield 'token', list(b[i:i + self.step])
            if cmd == 'cancel':
                self.cancelled += 1
                yield 'done', {'type': 'done', 'reason': 'cancel', 'prompt_tokens': len(ids), 'cached_tokens': self.cached, 'completion_tokens': sent + 99}
                return
        yield 'done', {'type': 'done', 'reason': 'length' if len(self.text.encode()) > max_tokens else 'stop', 'prompt_tokens': len(ids),
                       'cached_tokens': self.cached, 'completion_tokens': sent}


async def _collect(agen):
    out = []
    async for x in agen:
        out.append(x)
    return out


# ---- 1, 2: HTTP の枠組みと上限
@unittest.skipUnless(HAVE_TOK, 'tokenizer.json not found')
class TestHttpFraming(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = Harness()

    @classmethod
    def tearDownClass(cls):
        cls.h.close()

    def setUp(self):
        self.h.engine.script.clear()
        self.h.engine.delay = 0.0
        self.lim0 = dict(vars(self.h.app.limits))
        self.budget0 = self.h.app.body_budget

    def tearDown(self):
        for k, v in self.lim0.items():
            setattr(self.h.app.limits, k, v)
        self.h.app.body_budget = self.budget0

    def test_duplicate_conflicting_content_length_closes(self):
        body = b'{"messages":[{"role":"user","content":"x"}]}'
        smuggled = b'GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n'
        data = (b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: ' + str(len(body)).encode() + b'\r\nContent-Length: 0\r\n\r\n'
                + body + smuggled)
        out, closed = self.h.raw(data)
        self.assertEqual(_status(out), 400)
        self.assertIn(b'conflicting Content-Length', out)
        self.assertEqual(out.count(b'HTTP/1.1 '), 1)  # 後ろの要求は読まない（接続を使い回さない）
        self.assertIn(b'Connection: close', out)
        self.assertTrue(closed)
        # 同じ値の重複は RFC 9112 の範囲で受け付ける。カンマ区切りの食い違いは拒む
        out, _ = self.h.raw(b'GET /v1/models HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\nContent-Length: 0\r\nConnection: close\r\n\r\n')
        self.assertEqual(_status(out), 200)
        out, closed = self.h.raw(b'GET /v1/models HTTP/1.1\r\nHost: x\r\nContent-Length: 0, 5\r\n\r\n')
        self.assertEqual((_status(out), closed), (400, True))

    def test_invalid_content_length(self):
        for v in (b'+5', b'-1', b'5_0', b' 0x5', b'1e3', b''):
            out, closed = self.h.raw(b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: ' + v + b'\r\n\r\nhello')
            self.assertEqual((_status(out), closed), (400, True), v)

    def test_transfer_encoding_with_content_length_rejected(self):
        data = (b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 4\r\nTransfer-Encoding: chunked\r\n\r\n'
                b'0\r\n\r\nGET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n')
        out, closed = self.h.raw(data)
        self.assertEqual(_status(out), 400)
        self.assertEqual(out.count(b'HTTP/1.1 '), 1)
        self.assertTrue(closed)

    def test_unsupported_transfer_coding_501(self):
        for te in (b'gzip, chunked', b'gzip', b'chunked, chunked', b'identity'):
            out, closed = self.h.raw(b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: ' + te + b'\r\n\r\n0\r\n\r\n')
            self.assertEqual((_status(out), closed), (501, True), te)
        # Transfer-Encoding が 2 行に分かれていても同じ
        out, closed = self.h.raw(b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: gzip\r\n\r\n0\r\n\r\n')
        self.assertEqual((_status(out), closed), (501, True))

    def test_chunked_body_and_keepalive(self):
        self.h.engine.script += ['</think>\n\nfirst', '</think>\n\nsecond']
        b = json.dumps({'messages': [{'role': 'user', 'content': 'x'}]}).encode()
        chunked = f'{10:x}\r\n'.encode() + b[:10] + b'\r\n' + f'{len(b) - 10:x};ext=1\r\n'.encode() + b[10:] + b'\r\n0\r\nX-Trailer: 1\r\n\r\n'
        data = b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n' + chunked + _chat_req({'messages': [{'role': 'user', 'content': 'y'}]})
        out, closed = self.h.raw(data, wait=1.0)
        self.assertEqual(out.count(b'HTTP/1.1 200 OK'), 2, out[:400])
        self.assertIn(b'first', out)
        self.assertIn(b'second', out)
        self.assertFalse(closed)  # keep-alive のまま

    def test_chunked_body_limits(self):
        self.h.app.limits.max_body = 64
        out, closed = self.h.raw(b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n40\r\n' + b'a' * 64 + b'\r\n1\r\nb\r\n0\r\n\r\n')
        self.assertEqual((_status(out), closed), (413, True))
        out, closed = self.h.raw(b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n')
        self.assertEqual((_status(out), closed), (400, True))
        out, closed = self.h.raw(b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nabXX0\r\n\r\n')
        self.assertEqual((_status(out), closed), (400, True))  # データの後に CRLF がない
        self.assertEqual(self.h.app.body_budget.used, 0)

    def test_content_length_too_large_413(self):
        self.h.app.limits.max_body = 100
        out, closed = self.h.raw(b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 101\r\n\r\n')
        self.assertEqual((_status(out), closed), (413, True))

    def test_header_bytes_limit_431(self):
        out, closed = self.h.raw(b'GET /v1/models HTTP/1.1\r\nHost: x\r\nX-Big: ' + b'a' * (70 << 10) + b'\r\n\r\n')
        self.assertEqual((_status(out), closed), (431, True))
        many = b''.join(b'X-H%d: v\r\n' % i for i in range(150))
        out, closed = self.h.raw(b'GET /v1/models HTTP/1.1\r\nHost: x\r\n' + many + b'\r\n')
        self.assertEqual((_status(out), closed), (431, True))
        self.h.app.limits.max_header_bytes = 200  # 合計で数える（1 行ずつは小さくても）
        out, closed = self.h.raw(b'GET /v1/models HTTP/1.1\r\n' + b''.join(b'X-H%d: 0123456789\r\n' % i for i in range(20)) + b'\r\n')
        self.assertEqual((_status(out), closed), (431, True))

    def test_malformed_headers(self):
        for bad in (b'GET /v1/models HTTP/1.1\r\nNoColon\r\n\r\n', b'GET /v1/models HTTP/1.1\r\nBad Name: v\r\n\r\n',
                    b'GET /v1/models HTTP/1.1\r\nA: b\r\n folded\r\n\r\n', b'GET /v1/models HTTP/9.9\r\n\r\n', b'GARBAGE\r\n\r\n'):
            out, closed = self.h.raw(bad)
            self.assertEqual((_status(out), closed), (400, True), bad)

    def test_header_timeout_408(self):
        self.h.app.limits.header_timeout = 0.3
        t0 = time.time()
        out, closed = self.h.raw(b'GET /v1/models HTTP/1.1\r\nHost: x\r\n', wait=3)  # ヘッダの終わりを送らない
        self.assertEqual((_status(out), closed), (408, True))
        self.assertLess(time.time() - t0, 2.0)

    def test_body_timeout_408(self):
        self.h.app.limits.read_timeout = 0.3
        t0 = time.time()
        out, closed = self.h.raw(b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 100\r\n\r\n{"a"', wait=3)
        self.assertEqual((_status(out), closed), (408, True))
        self.assertLess(time.time() - t0, 2.0)
        self.assertEqual(self.h.app.body_budget.used, 0)

    def test_max_connections(self):
        self.h.app.limits.max_conns = 1
        idle = socket.create_connection(('127.0.0.1', self.h.port), timeout=5)
        try:
            t0 = time.time()
            while self.h.app.n_conns < 1 and time.time() - t0 < 3:
                time.sleep(0.01)
            out, closed = self.h.raw(b'GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n')
            self.assertEqual((_status(out), closed), (503, True))
            self.assertGreaterEqual(self.h.app.http['rejected_conns'], 1)
        finally:
            idle.close()
        t0 = time.time()
        while self.h.app.n_conns > 0 and time.time() - t0 < 3:
            time.sleep(0.01)
        out, _ = self.h.raw(b'GET /v1/models HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n')
        self.assertEqual(_status(out), 200)

    def test_inflight_body_budget(self):
        self.h.app.body_budget = U.ByteBudget(100)
        out, closed = self.h.raw(b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 1000\r\n\r\n' + b'x' * 1000)
        self.assertEqual((_status(out), closed), (503, True))
        self.assertEqual(self.h.app.body_budget.used, 0)
        self.h.engine.script.append('</think>\n\nok')  # 予算（100 B）の内側のボディ（46 B）は読んで処理し、終われば予算を返す
        out, _ = self.h.raw(_chat_req({'messages': [{'role': 'user', 'content': 'x'}]}, b'Connection: close\r\n'))
        self.assertEqual(_status(out), 200)
        self.assertEqual(self.h.app.body_budget.used, 0)

    def test_pipelined_requests(self):
        out, closed = self.h.raw(b'GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\nGET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n')
        self.assertEqual(out.count(b'HTTP/1.1 200 OK'), 2)
        self.assertTrue(closed)

    def test_http10_closes(self):
        out, closed = self.h.raw(b'GET /v1/models HTTP/1.0\r\n\r\n')
        self.assertEqual((_status(out), closed), (200, True))


# ---- 3: tool_choice
class TestToolPolicy(unittest.TestCase):
    T = [WEATHER_TOOL]

    def test_policy_modes(self):
        self.assertEqual(U.tool_policy(self.T, None, 'chat').mode, 'auto')
        self.assertEqual(U.tool_policy(self.T, 'none', 'chat').tools, [])
        self.assertEqual(U.tool_policy(self.T, 'required', 'chat').mode, 'required')
        p = U.tool_policy(self.T, {'type': 'function', 'function': {'name': 'get_weather'}}, 'chat')
        self.assertEqual((p.mode, p.name, len(p.tools)), ('named', 'get_weather', 1))
        self.assertEqual(U.tool_policy(self.T, {'type': 'function', 'name': 'get_weather'}, 'responses').mode, 'named')
        self.assertEqual(U.tool_policy(self.T, {'type': 'any'}, 'anthropic').mode, 'required')
        self.assertEqual(U.tool_policy(self.T, {'type': 'tool', 'name': 'get_weather'}, 'anthropic').mode, 'named')
        self.assertEqual(U.tool_policy(self.T, {'type': 'none'}, 'anthropic').mode, 'none')
        for tools, choice, api in ((self.T, 'sometimes', 'chat'), (self.T, {'type': 'function', 'function': {'name': 'nope'}}, 'chat'),
                                   ([], 'required', 'chat'), (self.T, {'type': 'web_search'}, 'responses'), (self.T, {'type': 'tool'}, 'anthropic'),
                                   (self.T, 'auto', 'anthropic'), ([{'type': 'function', 'function': {}}], None, 'chat')):
            with self.assertRaises(U.HttpError) as cm:
                U.tool_policy(tools, choice, api)
            self.assertEqual(cm.exception.code, 400, (choice, api))

    def test_parser_none_and_undeclared(self):
        s = '<tool_call>\n<function=get_weather>\n<parameter=city>\nA\n</parameter>\n</function>\n</tool_call>'
        p = U.Parser(False, [WEATHER_TOOL], tool_mode='none')
        p.feed(s)
        p.feed('', final=True)
        self.assertEqual(p.tool_calls, [])
        self.assertIn('<tool_call>', p.content)
        p = U.Parser(False, [], tool_mode='auto')  # 宣言したツールがない
        p.feed(s, final=True)
        self.assertEqual(p.tool_calls, [])
        p = U.Parser(False, [WEATHER_TOOL])
        p.feed(s.replace('get_weather', 'rm_rf'), final=True)  # 宣言のない名前
        self.assertEqual(p.tool_calls, [])
        self.assertIn('<function=rm_rf>', p.content)

    def test_check(self):
        U.ToolPolicy('auto', self.T).check([])
        with self.assertRaises(U.HttpError):
            U.ToolPolicy('required', self.T).check([])
        with self.assertRaises(U.HttpError):
            U.ToolPolicy('named', self.T, 'get_weather').check([{'name': 'other', 'arguments': {}}])
        U.ToolPolicy('named', self.T, 'get_weather').check([{'name': 'get_weather', 'arguments': {}}])


@unittest.skipUnless(HAVE_TOK, 'tokenizer.json not found')
class TestToolChoiceHttp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = Harness()

    @classmethod
    def tearDownClass(cls):
        cls.h.close()

    def setUp(self):
        self.h.engine.script.clear()
        self.h.engine.delay = 0.0

    def chat(self, **kw):
        body = {'messages': [{'role': 'user', 'content': '天気'}], 'tools': [WEATHER_TOOL], **kw}
        st, _, d = self.h.req('POST', '/v1/chat/completions', body)
        return st, json.loads(d)

    def test_chat_none_is_plain_text(self):
        self.h.engine.script.append(TOOL_OUT)
        st, r = self.chat(tool_choice='none')
        self.assertEqual(st, 200)
        m = r['choices'][0]
        self.assertNotIn('tool_calls', m['message'])
        self.assertEqual(m['finish_reason'], 'stop')
        self.assertIn('<tool_call>', m['message']['content'])

    def test_chat_auto_undeclared(self):
        self.h.engine.script.append(TOOL_OUT.replace('get_weather', 'delete_everything'))
        st, r = self.chat(tool_choice='auto')
        self.assertEqual(st, 200)
        self.assertNotIn('tool_calls', r['choices'][0]['message'])
        self.assertEqual(r['choices'][0]['finish_reason'], 'stop')

    def test_chat_required(self):
        self.h.engine.script.append(TOOL_OUT)
        st, r = self.chat(tool_choice='required')
        self.assertEqual((st, r['choices'][0]['finish_reason']), (200, 'tool_calls'))
        self.h.engine.script.append('</think>\n\nただの文')
        st, r = self.chat(tool_choice='required')
        self.assertEqual(st, 500)
        self.assertIn('tool call', r['error']['message'])
        # stream: 最後に error のイベント
        self.h.engine.script.append('</think>\n\nただの文')
        st, _, d = self.h.req('POST', '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'x'}], 'tools': [WEATHER_TOOL], 'tool_choice': 'required', 'stream': True})
        self.assertEqual(st, 200)
        self.assertIn(b'"error"', d)
        self.assertNotIn(b'[DONE]', d)

    def test_chat_named(self):
        other = {'type': 'function', 'function': {'name': 'other', 'parameters': {'type': 'object', 'properties': {}}}}
        self.h.engine.script.append(TOOL_OUT)
        st, r = self.chat(tools=[WEATHER_TOOL, other], tool_choice={'type': 'function', 'function': {'name': 'get_weather'}})
        self.assertEqual(r['choices'][0]['message']['tool_calls'][0]['function']['name'], 'get_weather')
        p = tok().decode(self.h.engine.submits[-1]['prompt'])
        self.assertIn('"get_weather"', p)
        self.assertNotIn('"other"', p)  # 名指しのツールだけを載せる
        self.h.engine.script.append(TOOL_OUT)  # 名指ししていない（宣言はある）ツールを呼んだ: 失敗
        st, r = self.chat(tools=[WEATHER_TOOL, other], tool_choice={'type': 'function', 'function': {'name': 'other'}})
        self.assertEqual(st, 500)
        st, r = self.chat(tool_choice={'type': 'function', 'function': {'name': 'nope'}})
        self.assertEqual(st, 400)
        st, r = self.chat(tools=[], tool_choice='required')
        self.assertEqual(st, 400)

    def test_responses_and_messages(self):
        tool = {'type': 'function', 'name': 'get_weather', 'parameters': WEATHER_TOOL['function']['parameters']}
        self.h.engine.script.append(TOOL_OUT)
        st, _, d = self.h.req('POST', '/v1/responses', {'input': '天気', 'tools': [tool], 'tool_choice': 'none'})
        r = json.loads(d)
        self.assertEqual(st, 200)
        self.assertEqual([o['type'] for o in r['output'] if o['type'] == 'function_call'], [])
        self.h.engine.script.append('</think>\n\n文だけ')
        st, _, d = self.h.req('POST', '/v1/responses', {'input': '天気', 'tools': [tool], 'tool_choice': {'type': 'function', 'name': 'get_weather'}})
        self.assertEqual(st, 500)
        st, _, d = self.h.req('POST', '/v1/responses', {'input': '天気', 'tools': [tool], 'tool_choice': {'type': 'file_search'}})
        self.assertEqual(st, 400)
        atool = {'name': 'get_weather', 'input_schema': WEATHER_TOOL['function']['parameters']}
        self.h.engine.script.append(TOOL_OUT.split('</think>\n\n', 1)[1])
        st, _, d = self.h.req('POST', '/v1/messages', {'max_tokens': 300, 'tools': [atool], 'tool_choice': {'type': 'none'}, 'messages': [{'role': 'user', 'content': 'x'}]})
        r = json.loads(d)
        self.assertEqual((st, r['stop_reason']), (200, 'end_turn'))
        self.h.engine.script.append('文だけ')
        st, _, d = self.h.req('POST', '/v1/messages', {'max_tokens': 300, 'tools': [atool], 'tool_choice': {'type': 'any'}, 'messages': [{'role': 'user', 'content': 'x'}]})
        self.assertEqual(st, 500)
        self.assertEqual(json.loads(d)['type'], 'error')
        self.h.engine.script.append(TOOL_OUT.split('</think>\n\n', 1)[1])
        st, _, d = self.h.req('POST', '/v1/messages', {'max_tokens': 300, 'tools': [atool], 'tool_choice': {'type': 'tool', 'name': 'get_weather'}, 'messages': [{'role': 'user', 'content': 'x'}]})
        self.assertEqual(json.loads(d)['stop_reason'], 'tool_use')

    # ---- 4: max_tokens で切れた <tool_call> は呼び出しにしない
    def test_truncated_tool_call_not_emitted(self):
        n = len(tok().encode(TOOL_OUT))
        for cut in (n - 1, n - 4, n - 12, n - 30):
            self.h.engine.script.append(TOOL_OUT)
            st, r = self.chat(max_tokens=cut)
            c = r['choices'][0]
            self.assertEqual(c['finish_reason'], 'length', cut)
            self.assertNotIn('tool_calls', c['message'], cut)
            self.assertIn('<tool_call>', c['message']['content'])

    # ---- 5: --thinking off（要求に指定なし）でテンプレートと解析が同じ値を使う
    def test_thinking_default_off_consistent(self):
        self.h.app.thinking_default = False
        try:
            self.h.engine.script.append('plain answer')
            st, r = self.chat(tools=[])
            self.assertEqual(r['choices'][0]['message']['content'], 'plain answer')
            self.assertNotIn('reasoning_content', r['choices'][0]['message'])
            self.assertTrue(tok().decode(self.h.engine.submits[-1]['prompt']).endswith('<think>\n\n</think>\n\n'))
            self.h.engine.script.append('plain answer')
            st, _, d = self.h.req('POST', '/v1/responses', {'input': 'x'})
            r = json.loads(d)
            self.assertEqual(([o['type'] for o in r['output']], r['output_text']), (['message'], 'plain answer'))
            self.assertTrue(tok().decode(self.h.engine.submits[-1]['prompt']).endswith('<think>\n\n</think>\n\n'))
            # 思考の強さを明示したら思考あり（テンプレートも解析も）
            self.h.engine.script.append('考え\n</think>\n\n答え')
            st, r = self.chat(tools=[], reasoning_effort='low')
            self.assertEqual((r['choices'][0]['message']['reasoning_content'], r['choices'][0]['message']['content']), ('考え', '答え'))
            self.assertTrue(tok().decode(self.h.engine.submits[-1]['prompt']).endswith('<think>\n'))
        finally:
            self.h.app.thinking_default = None

    # ---- 6: Responses の自分の出力（reasoning_text、summary は空）を input に戻す
    def test_responses_reasoning_roundtrip(self):
        self.h.engine.script.append('深く考えた\n</think>\n\n結果です')
        st, _, d = self.h.req('POST', '/v1/responses', {'input': 'こんにちは'})
        r = json.loads(d)
        self.assertEqual(r['output'][0]['type'], 'reasoning')
        self.assertEqual(r['output'][0]['summary'], [])
        self.h.engine.script.append('</think>\n\n続き')
        st, _, d = self.h.req('POST', '/v1/responses', {'input': [{'role': 'user', 'content': 'こんにちは'}] + r['output'] + [{'role': 'user', 'content': '続けて'}]})
        self.assertEqual(st, 200, d)
        self.assertEqual(json.loads(d)['output_text'], '続き')
        p = tok().decode(self.h.engine.submits[-1]['prompt'])
        self.assertIn('深く考えた', p)
        self.assertIn('結果です', p)
        # 知らない部品は 500 ではなく 400
        st, _, d = self.h.req('POST', '/v1/responses', {'input': [{'type': 'reasoning', 'content': [{'type': 'mystery'}]}, {'role': 'user', 'content': 'x'}]})
        self.assertEqual(st, 400)
        st, _, d = self.h.req('POST', '/v1/responses', {'input': [{'role': 'user', 'content': [{'type': 'mystery'}]}]})
        self.assertEqual(st, 400)

    # ---- 13: 停止文字列でこちらから止めても usage は 0 にならない
    def test_local_stop_usage(self):
        self.h.engine.script.append('</think>\n\none two STOP three four five six seven eight nine ten')
        self.h.engine.delay = 0.01
        st, _, d = self.h.req('POST', '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'count'}], 'stop': ['STOP']})
        r = json.loads(d)
        self.assertEqual(r['choices'][0]['message']['content'], 'one two ')
        u = r['usage']
        self.assertGreater(u['completion_tokens'], 0)
        self.assertLess(u['completion_tokens'], len(tok().encode('</think>\n\none two STOP three four five six seven eight nine ten')))
        self.assertEqual(u['prompt_tokens'], len(self.h.engine.submits[-1]['prompt']))
        self.assertEqual(u['prompt_tokens_details']['cached_tokens'], 4)  # cancel の done から
        self.assertEqual(u['total_tokens'], u['prompt_tokens'] + u['completion_tokens'])
        self.h.engine.script.append('alpha beta ### gamma delta epsilon')
        st, _, d = self.h.req('POST', '/v1/messages', {'max_tokens': 50, 'stop_sequences': ['###'], 'messages': [{'role': 'user', 'content': 'x'}]})
        r = json.loads(d)
        self.assertGreater(r['usage']['output_tokens'], 0)
        self.assertEqual(r['usage']['cache_read_input_tokens'], 4)

    # ---- 9: 応答を書く前（待ち行列・prefill・ツール呼び出しを溜めている間）の切断でもすぐ cancel
    def _disconnect_and_wait_cancel(self, body):
        n0 = len(self.h.engine.cancels)
        s = socket.create_connection(('127.0.0.1', self.h.port), timeout=5)
        s.sendall(_chat_req(body))
        t0 = time.time()
        while len(self.h.engine.submits) == 0 or (time.time() - t0 < 0.2):
            time.sleep(0.02)
        s.close()
        t1 = time.time()
        while len(self.h.engine.cancels) == n0 and time.time() - t1 < 3:
            time.sleep(0.02)
        self.assertEqual(len(self.h.engine.cancels), n0 + 1)
        self.assertLess(time.time() - t1, 1.5)
        t1 = time.time()
        while self.h.app.n_conns > 0 and time.time() - t1 < 3:
            time.sleep(0.02)
        self.assertEqual(self.h.client.queues, {})

    def test_disconnect_during_prefill(self):
        self.h.engine.script.append('__HOLD__')
        self._disconnect_and_wait_cancel({'messages': [{'role': 'user', 'content': 'x'}]})
        self.h.engine.script.append('__HOLD__')
        self._disconnect_and_wait_cancel({'messages': [{'role': 'user', 'content': 'x'}], 'stream': True})

    def test_disconnect_while_buffering_tool_call(self):
        self.h.engine.script.append('</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\n' + '東京' * 300)
        self.h.engine.delay = 0.02
        self._disconnect_and_wait_cancel({'messages': [{'role': 'user', 'content': 'x'}], 'tools': [WEATHER_TOOL], 'stream': True})


# ---- 4, 12: パーサ
class TestParserFixes(unittest.TestCase):
    def test_unterminated_blocks(self):
        full = TOOL_OUT.split('</think>\n\n', 1)[1]
        for cut in range(len('調べます。\n\n<tool_call>') + 1, len(full) - 1):
            p = U.Parser(False, [WEATHER_TOOL])
            p.feed(full[:cut])
            p.feed('', final=True)
            self.assertEqual(p.tool_calls, [], repr(full[:cut][-30:]))
        p = U.Parser(False, [WEATHER_TOOL])
        p.feed(full, final=True)
        self.assertEqual(len(p.tool_calls), 1)

    def test_incomplete_inner_tags(self):
        for block in ('<function=get_weather>\n<parameter=city>\n東京\n</parameter>\n',                      # </function> なし
                      '<function=get_weather>\n<parameter=city>\n東京\n</function>',                          # </parameter> なし
                      '<function=get_weather>\n<parameter=city>\n東京\n</parameter>\njunk\n</function>',     # 間に余計な文
                      '<function=get_weather\n</function>'):
            self.assertIsNone(U.parse_tool_call(block, [WEATHER_TOOL]), block)
            p = U.Parser(False, [WEATHER_TOOL])
            p.feed('<tool_call>' + block + '</tool_call>', final=True)
            self.assertEqual(p.tool_calls, [])
            self.assertIn(block, p.content)
        self.assertEqual(U.parse_tool_call('<function=get_weather>\n</function>', [WEATHER_TOOL]), {'name': 'get_weather', 'arguments': {}})

    def test_earliest_stop(self):
        for chunks in (['xxAyyB'], ['xx', 'AyyB'], ['x', 'x', 'A', 'y', 'y', 'B']):
            p = U.Parser(False, [], stops=['B', 'A'])
            for c in chunks:
                p.feed(c)
            self.assertEqual((p.content, p.stopped), ('xx', 'A'), chunks)
        p = U.Parser(False, [], stops=['long-stop', 'g'])
        p.feed('ab g long-stop')
        self.assertEqual((p.content, p.stopped), ('ab ', 'g'))
        p = U.Parser(False, [WEATHER_TOOL], stops=['Z', 'Y'])  # <tool_call> より前の停止文字列が勝つ
        p.feed('aY<tool_call>\n<function=get_weather>\n</function>\n</tool_call>Z', final=True)
        self.assertEqual((p.content, p.stopped, p.tool_calls), ('a', 'Y', []))


# ---- 10, 11: JSON Schema
class TestSchemaFixes(unittest.TestCase):
    def test_oneof_exactly_one(self):
        s = {'oneOf': [{'type': 'integer'}, {'type': 'number'}]}
        self.assertFalse(U.validate(5, s))       # 5 は両方に合う
        self.assertTrue(U.validate(5.5, s))
        self.assertEqual(U.coerce('5.5', s), 5.5)
        self.assertEqual(U.coerce('5', s), '5')  # どう合わせても oneOf を満たさない: 元のまま
        s2 = {'oneOf': [{'type': 'string', 'enum': ['a', 'b']}, {'type': 'string', 'enum': ['a', 'c']}]}
        self.assertFalse(U.validate('a', s2))
        self.assertTrue(U.validate('b', s2))
        s3 = {'oneOf': [{'type': 'object', 'properties': {'k': {'type': 'integer'}}}, {'type': 'object', 'properties': {'k': {'type': 'string'}}, 'required': ['k']}]}
        r = U.coerce('{"k": "1"}', s3)
        self.assertTrue(U.validate(r, s3), r)
        s4 = {'type': 'object', 'properties': {'v': {'oneOf': [{'type': 'integer'}, {'type': 'boolean'}]}}}
        self.assertEqual(U.coerce('{"v": "true"}', s4), {'v': True})
        self.assertEqual(U.coerce('{"v": "3"}', s4), {'v': 3})

    def test_bool_int_equality(self):
        self.assertFalse(U.validate(True, {'enum': [1]}))
        self.assertFalse(U.validate(1, {'enum': [True]}))
        self.assertFalse(U.validate(0, {'const': False}))
        self.assertFalse(U.validate(False, {'const': 0}))
        self.assertTrue(U.validate(1.0, {'enum': [1]}))
        self.assertTrue(U.validate(True, {'const': True}))
        self.assertFalse(U.validate([1], {'const': [True]}))
        self.assertFalse(U.validate({'a': 1}, {'enum': [{'a': True}]}))
        self.assertEqual(U.coerce('true', {'enum': [1, True]}), True)
        self.assertEqual(U.coerce('1', {'enum': [True, 1]}), 1)
        self.assertEqual(U.coerce('1', {'const': 1}), 1)
        self.assertEqual(U.coerce('true', {'const': 1}), 'true')
        self.assertTrue(U.json_eq({'a': [1, 2.0]}, {'a': [1.0, 2]}))
        self.assertFalse(U.json_eq(1, '1'))

    def test_cyclic_refs(self):
        s = {'$defs': {'A': {'anyOf': [{'$ref': '#/$defs/A'}, {'type': 'integer'}]}}, '$ref': '#/$defs/A'}
        self.assertFalse(U.validate('x', s))
        self.assertTrue(U.validate(3, s))
        self.assertEqual(U.coerce('3', s), 3)
        s2 = {'$defs': {'B': {'allOf': [{'$ref': '#/$defs/B', 'description': 'extra keys make a new dict each time'}]}}, '$ref': '#/$defs/B'}
        U.validate(1, s2)
        self.assertEqual(U.coerce('1', s2), '1')
        s3 = {'$defs': {'C': {'oneOf': [{'$ref': '#/$defs/D'}, {'type': 'null'}]}, 'D': {'anyOf': [{'$ref': '#/$defs/C', 'title': 't'}, {'type': 'boolean'}]}},
              '$ref': '#/$defs/C'}
        for v in ('true', 'null', 'zz', '{"a": 1}'):
            U.validate(v, s3)
            U.coerce(v, s3)
        self.assertEqual(U.coerce('true', s3), True)
        # 循環するスキーマを引数に持つツールの呼び出しも例外なく読める
        tool = {'type': 'function', 'function': {'name': 'f', 'parameters': {'type': 'object', '$defs': s['$defs'], 'properties': {'a': {'$ref': '#/$defs/A'}}}}}
        self.assertEqual(U.parse_tool_call('<function=f>\n<parameter=a>\n7\n</parameter>\n</function>', [tool]), {'name': 'f', 'arguments': {'a': 7}})

    def test_work_budget_and_depth(self):
        # 枝が指数的に増えるスキーマでも、上限で止まる
        s = {'anyOf': [{'anyOf': [{'anyOf': [{'type': 'string', 'pattern': 'q'}] * 6}] * 6}] * 6 + [{'type': 'integer'}]}
        t0 = time.time()
        U.coerce('hello', s)
        U.validate('hello', s)
        self.assertLess(time.time() - t0, 5)
        deep = '[' * 100000 + ']' * 100000
        self.assertEqual(U.coerce(deep, {'type': 'array'}), deep)  # json.loads の再帰の上限でも落ちない
        rec = {'type': 'array', 'items': {'$ref': '#'}}
        d300 = '[' * 300 + ']' * 300
        self.assertEqual(U.coerce(d300, rec), d300)  # 深さの上限: 例外ではなく元の値
        tree = {'$defs': {'N': {'type': 'array', 'items': {'$ref': '#/$defs/N'}}}, '$ref': '#/$defs/N'}
        v = json.loads('[' * 200 + ']' * 200)
        self.assertFalse(U.validate(v, tree))  # 深すぎる: 例外ではなく False
        self.assertTrue(U.validate([[[]]], tree))


# ---- 7: 呼び手の正規表現
class TestRegexSandbox(unittest.TestCase):
    def test_basic_and_guards(self):
        sb = U.RegexSandbox(timeout=0.5)
        try:
            self.assertTrue(sb.search(r'^\d{3}-\d{4}$', '123-4567'))
            self.assertFalse(sb.search(r'^\d+$', 'abc'))
            self.assertIsNone(sb.search('(', 'x'))                      # 壊れた式
            t0 = time.time()
            self.assertIsNone(sb.search(r'^(a+)+$', 'a' * 50 + 'b'))   # 入れ子の量指定は評価しない
            self.assertIsNone(sb.search(r'(\w+\s?)*$', 'x'))
            self.assertIsNone(sb.search(r'(a)\1', 'aa'))                # 後方参照
            self.assertIsNone(sb.search('a' * 600, 'a'))                # 長すぎる式
            self.assertIsNone(sb.search('a', 'a' * 10000))              # 長すぎる文字列
            self.assertLess(time.time() - t0, 0.2)
            t0 = time.time()
            self.assertIsNone(sb.search(r'(a|aa)*c', 'a' * 40))         # 静的な検査をすり抜ける破局的な式: 時間切れで子を kill
            self.assertLess(time.time() - t0, 2.0)
            self.assertEqual(sb.timeouts, 1)
            self.assertTrue(sb.search(r'b', 'abc'))                     # kill の後も次の子で動く
            t0 = time.time()
            self.assertIsNone(sb.search(r'(a|aa)*c', 'a' * 40))         # 時間切れも覚える（もう待たない）
            self.assertLess(time.time() - t0, 0.1)
        finally:
            sb.close()

    def test_pattern_does_not_stall_event_loop(self):
        """破局的な pattern を持つツールの呼び出しを解析している間も、イベントループは止まらない"""
        schema = {'type': 'object', 'properties': {'v': {'anyOf': [{'type': 'string', 'pattern': '(a|aa)*c'}, {'type': 'integer'}]}}}
        tool = {'type': 'function', 'function': {'name': 'f', 'parameters': schema}}
        text = '<tool_call>\n<function=f>\n<parameter=v>\n' + 'a' * 36 + '\n</parameter>\n</function>\n</tool_call>'
        old = U.REGEX
        U.REGEX = U.RegexSandbox(timeout=0.8)

        async def main():
            app = U.App(ScriptEngine(text, step=8), FakeTok(), 'qwen3.8-125b', 't')
            lag = [0.0]
            stop = asyncio.Event()

            async def ticker():
                loop = asyncio.get_running_loop()
                while not stop.is_set():
                    t = loop.time()
                    await asyncio.sleep(0.01)
                    lag[0] = max(lag[0], loop.time() - t - 0.01)
            tk = asyncio.create_task(ticker())
            out = await _collect(app.run('p', False, [tool], {}, 1000, []))
            stop.set()
            await tk
            return out, lag[0]
        try:
            t0 = time.time()
            out, lag = asyncio.run(main())
            self.assertGreaterEqual(time.time() - t0, 0.7)  # 時間切れまで待った（= 評価はしている）
            self.assertLess(lag, 0.3)
            info = out[-1][1]
            self.assertEqual(info['tool_calls'], [{'name': 'f', 'arguments': {'v': 'a' * 36}}])
            self.assertEqual(U.REGEX.timeouts, 1)
        finally:
            U.REGEX.close()
            U.REGEX = old


# ---- 8: 制御の要求の id、遅れた行
@unittest.skipUnless(HAVE_TOK, 'tokenizer.json not found')
class TestEngineClient(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = Harness()

    @classmethod
    def tearDownClass(cls):
        cls.h.close()

    def test_control_reply_correlated_by_id(self):
        c, e = self.h.client, self.h.engine
        e.ctrl_delay = {'health': 0.3, 'metrics': 0.6}
        try:
            d0 = c.dropped
            with self.assertRaises(asyncio.TimeoutError):
                self.h.call(c.query('health', timeout=0.1))
            m = self.h.call(c.query('metrics', timeout=3))  # 時間切れの health の返事（0.3 s）が先に届くが、それを受け取らない
            self.assertEqual(m['type'], 'metrics')
            self.assertGreaterEqual(c.dropped, d0 + 1)
            self.assertEqual(c.waiters, {})
        finally:
            e.ctrl_delay = {}
        st = self.h.call(c.query('health', timeout=3))
        self.assertEqual(st['type'], 'status')
        self.assertTrue(st['id'].startswith('c'))

    def test_orphan_generation_messages_dropped(self):
        c, e = self.h.client, self.h.engine
        e.script.append('word ' * 200)
        e.delay = 0.01
        e.late_after_cancel = True
        try:
            d0 = c.dropped

            async def go():
                g = c.generate([1, 2, 3], 500, {'temperature': 0.0}, [])
                async for kind, v in g:
                    if kind == 'token':
                        break
                await g.aclose()  # 返事を待たずに抜ける: 後から来るトークンと done は行き場がない
                await asyncio.sleep(0.3)
            self.h.call(go())
            self.assertEqual(c.queues, {})
            self.assertGreaterEqual(c.dropped, d0 + 2)  # 遅れたトークン + done(cancel)
            self.assertFalse(hasattr(c, 'ctrl'))         # 溜まり続ける制御のキューはもうない
        finally:
            e.late_after_cancel = False
            e.delay = 0.0

    def test_asend_cancel_returns_ack(self):
        c, e = self.h.client, self.h.engine
        e.script.append('word ' * 200)
        e.delay = 0.01
        try:
            async def go():
                g = c.generate([1, 2, 3], 500, {'temperature': 0.0}, [])
                async for kind, v in g:
                    if kind == 'token':
                        break
                kind, ack = await g.asend('cancel')
                await g.aclose()
                return kind, ack
            kind, ack = self.h.call(go())
            self.assertEqual((kind, ack['reason'], ack['cached_tokens']), ('done', 'cancel', 4))
        finally:
            e.delay = 0.0


# ---- 13: App.run の usage（ソケットなし）
class TestRunUsage(unittest.TestCase):
    def test_local_stop_counts(self):
        text = 'hello world STOP more text after the stop'
        eng = ScriptEngine(text, step=4, cached=7)
        app = U.App(eng, FakeTok(), 'qwen3.8-125b', 't')
        out = asyncio.run(_collect(app.run('prompt', False, [], {}, 100, ['STOP'])))
        info = out[-1][1]
        self.assertEqual(info['content'], 'hello world ')
        self.assertEqual(info['reason'], 'stop')
        self.assertEqual(eng.cancelled, 1)
        self.assertEqual(info['completion_tokens'], 16)  # 4 バイト × 4 回（STOP を含む塊まで）。エンジンの数（+99）ではない
        self.assertEqual((info['prompt_tokens'], info['cached_tokens']), (6, 7))
        out = asyncio.run(_collect(U.App(ScriptEngine(text), FakeTok(), 'qwen3.8-125b', 't').run('prompt', False, [], {}, 100, [])))
        self.assertEqual(out[-1][1]['completion_tokens'], len(text))


# ---- 14: エンジンの子プロセスの後始末
def _pid_gone(pid):
    try:
        os.kill(pid, 0)  # ゾンビ（刈り取られていない）なら成功する
    except ProcessLookupError:
        return True
    return False


class TestChildLifecycle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='senkouchild-')
        self.pidf = os.path.join(self.tmp, 'pid')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def child(self, ready=True, ignore_term=True, exit_code=None):
        code = ['import os, signal, sys, time',
                f'open({self.pidf!r}, "w").write(str(os.getpid()))']
        if ignore_term:
            code.append('signal.signal(signal.SIGTERM, signal.SIG_IGN)')
        if exit_code is not None:
            code.append(f'sys.exit({exit_code})')
        if ready:
            code.append('print("READY {}", flush=True)')
        code.append('time.sleep(60)')
        return [sys.executable, '-c', '\n'.join(code)]

    def pid(self):
        return int(Path(self.pidf).read_text())

    def test_stop_child_escalates_to_kill_and_reaps(self):
        async def go():
            e = U.EngineClient()
            e.proc = await asyncio.create_subprocess_exec(*self.child(ready=False))
            t0 = time.time()
            while not os.path.exists(self.pidf) and time.time() - t0 < 5:
                await asyncio.sleep(0.02)
            await asyncio.sleep(0.1)
            t0 = time.time()
            await e.stop_child(grace=0.2, term_wait=0.3)
            return e.proc.returncode, time.time() - t0
        rc, dt = asyncio.run(go())
        self.assertEqual(rc, -signal.SIGKILL)  # SIGTERM を無視したので SIGKILL
        self.assertLess(dt, 3)
        self.assertTrue(_pid_gone(self.pid()))

    def test_stop_child_terminate_suffices(self):
        async def go():
            e = U.EngineClient()
            e.proc = await asyncio.create_subprocess_exec(*self.child(ready=False, ignore_term=False))
            t0 = time.time()
            while not os.path.exists(self.pidf) and time.time() - t0 < 5:
                await asyncio.sleep(0.02)
            await e.stop_child(grace=0.2, term_wait=5)
            return e.proc.returncode
        self.assertEqual(asyncio.run(go()), -signal.SIGTERM)
        self.assertTrue(_pid_gone(self.pid()))

    def args(self, spawn):
        import argparse
        return argparse.Namespace(spawn=spawn, sock=os.path.join(self.tmp, 'e.sock'), arch='qwen3.8-125b', tokenizer=str(TOK_DIR or ''), model_name='', max_tokens=16,
                                  api_key='', thinking='auto', log_raw=False, host='127.0.0.1', port=0, engine_timeout=0.3,
                                  shutdown_timeout=0.2, term_timeout=0.3, max_conns=4)

    def test_amain_startup_failure_reaps_child(self):
        # READY は出すがソケットを作らない（つなげない）エンジン: 起動に失敗しても子を止めて刈り取る
        with self.assertRaises((FileNotFoundError, ConnectionRefusedError, U.EngineError)):
            asyncio.run(U.amain(self.args(self.child(ready=True, ignore_term=True))))
        self.assertTrue(_pid_gone(self.pid()))

    def test_amain_child_exits_before_ready(self):
        with self.assertRaises(U.EngineError):
            asyncio.run(U.amain(self.args(self.child(ready=False, ignore_term=False, exit_code=3))))
        self.assertTrue(_pid_gone(self.pid()))

if __name__ == '__main__':
    unittest.main(verbosity=2)
