#!/usr/bin/env python3
"""Deterministic mock upstream that speaks both OpenAI chat and Anthropic wires,
emitting a canned tool call when the request defines tools. Used to exercise the
gateway's protocol translation without a real model. Usage: mock_upstream.py PORT
"""
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

ARGS = ['{"loc', 'ation":"', 'Paris"}']  # streamed tool-arg pieces -> {"location":"Paris"}


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get('content-length', 0))
        req = json.loads(self.rfile.read(n) or b'{}')
        if self.path.endswith('/chat/completions'):
            self.openai_chat(req)
        elif self.path.endswith('/messages'):
            self.anthropic(req)
        else:
            self.send_response(404); self.end_headers()

    def _sse(self):
        self.send_response(200)
        self.send_header('content-type', 'text/event-stream')
        self.end_headers()

    def w(self, s):
        self.wfile.write(s.encode()); self.wfile.flush()

    def openai_chat(self, req):
        self._sse()
        cid, model = 'chatcmpl-mock', req.get('model', 'mock')

        def chunk(delta, finish=None):
            return {'id': cid, 'object': 'chat.completion.chunk', 'created': 0, 'model': model,
                    'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]}

        self.w('data: %s\n\n' % json.dumps(chunk({'role': 'assistant'})))
        if req.get('tools'):
            self.w('data: %s\n\n' % json.dumps(chunk({'tool_calls': [
                {'index': 0, 'id': 'call_mock1', 'type': 'function',
                 'function': {'name': 'get_weather', 'arguments': ''}}]})))
            for piece in ARGS:
                self.w('data: %s\n\n' % json.dumps(chunk(
                    {'tool_calls': [{'index': 0, 'function': {'arguments': piece}}]})))
            self.w('data: %s\n\n' % json.dumps(chunk({}, 'tool_calls')))
        else:
            for piece in ['mock ', 'reply']:
                self.w('data: %s\n\n' % json.dumps(chunk({'content': piece})))
            self.w('data: %s\n\n' % json.dumps(chunk({}, 'stop')))
        self.w('data: %s\n\n' % json.dumps({'id': cid, 'object': 'chat.completion.chunk',
               'created': 0, 'model': model, 'choices': [],
               'usage': {'prompt_tokens': 11, 'completion_tokens': 7, 'total_tokens': 18}}))
        self.w('data: [DONE]\n\n')

    def anthropic(self, req):
        self._sse()
        model = req.get('model', 'mock')

        def ev(name, data):
            self.w('event: %s\ndata: %s\n\n' % (name, json.dumps(data)))

        ev('message_start', {'type': 'message_start', 'message': {
            'id': 'msg_mock', 'type': 'message', 'role': 'assistant', 'model': model,
            'content': [], 'stop_reason': None, 'stop_sequence': None,
            'usage': {'input_tokens': 9, 'output_tokens': 0}}})
        ev('content_block_start', {'type': 'content_block_start', 'index': 0,
           'content_block': {'type': 'text', 'text': ''}})
        ev('content_block_delta', {'type': 'content_block_delta', 'index': 0,
           'delta': {'type': 'text_delta', 'text': 'mock anthropic'}})
        ev('content_block_stop', {'type': 'content_block_stop', 'index': 0})
        stop = 'end_turn'
        if req.get('tools'):
            ev('content_block_start', {'type': 'content_block_start', 'index': 1,
               'content_block': {'type': 'tool_use', 'id': 'toolu_mock', 'name': 'get_weather', 'input': {}}})
            for piece in ARGS:
                ev('content_block_delta', {'type': 'content_block_delta', 'index': 1,
                   'delta': {'type': 'input_json_delta', 'partial_json': piece}})
            ev('content_block_stop', {'type': 'content_block_stop', 'index': 1})
            stop = 'tool_use'
        ev('message_delta', {'type': 'message_delta',
           'delta': {'stop_reason': stop, 'stop_sequence': None}, 'usage': {'output_tokens': 7}})
        ev('message_stop', {'type': 'message_stop'})

    def log_message(self, *a):
        pass


if __name__ == '__main__':
    HTTPServer(('127.0.0.1', int(sys.argv[1])), H).serve_forever()
