"""serve/test_prompt_cache_switch.py - the prompt caches keep nothing across a model switch (no GPU, no pack).

0.2.20-poly.9 keeps the rendered and tokenized prompts, and the template's constants, between requests.  Their keys
are the request's messages, tools and settings -- no model, tokenizer or template -- and switch_model() reuses the one
Service: a prompt the model being left had encoded was then handed to the new model, which refused it ("a token id is
outside the vocabulary").  This runs the mock engine and ByteTokenizer, whose ids a subclass shifts, so the test can
tell the two models' encodings apart.

    python -m unittest serve.test_prompt_cache_switch -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate, openai_to_messages  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service  # noqa: E402


class ShiftedByteTokenizer(ByteTokenizer):
    """Another model's tokenizer: the same text, ids this model's vocabulary does not have (ByteTokenizer's + 1000)."""

    SHIFT = 1000

    def encode_marked(self, text, parse_special=False, plain=()):
        ids, marks = super().encode_marked(text, parse_special, plain)
        return [i + self.SHIFT for i in ids], marks


class PromptCachesAcrossAModelSwitch(unittest.TestCase):
    def service(self, tokenizer=None):
        tok = tokenizer or ByteTokenizer()
        template = ChatTemplate(Path(__file__).with_name("chat_template.jinja"))
        return Service(MockEngine(tok, "ok"), tok, template)

    def request(self):
        return openai_to_messages({"messages": [{"role": "user", "content": "haz un ls"}]})

    def switch(self, svc, tokenizer):
        """switch_model()'s part after the engines: the new tokenizer and template, then _read_tokenizer()."""
        svc.tok = tokenizer
        svc._read_tokenizer(tokenizer)

    def test_a_switch_keeps_no_prompt_of_the_model_it_left(self):
        svc = self.service()
        messages, tools, kwargs = self.request()
        before = svc.encode_prompt(messages, tools, kwargs)
        self.assertTrue(svc._exact_prompt_cache)        # the cache this is about is in use
        svc._render_inc_cache[("k",)] = ("frozen", "raw")
        svc._tpl_const_cache["k"] = "banner"
        self.switch(svc, ShiftedByteTokenizer())
        self.assertFalse(svc._exact_prompt_cache, "the kept prompts of the earlier model survived the switch")
        self.assertFalse(svc._render_inc_cache, "the kept renderings of the earlier model survived the switch")
        self.assertFalse(svc._tpl_const_cache, "the earlier model's template constants survived the switch")
        after = svc.encode_prompt(messages, tools, kwargs)
        self.assertNotEqual(after, before, "the earlier model's ids came back for the same request")
        self.assertTrue(all(i >= 1000 for i in after), f"not the new model's ids: {after[:8]}")

    def test_the_mock_template_encodes_the_same_request_twice_to_its_own_ids(self):
        """The parity this rests on: without a switch, one model's kept prompt is its own (the cache is not wrong)."""
        svc = self.service()
        messages, tools, kwargs = self.request()
        self.assertEqual(svc.encode_prompt(messages, tools, kwargs), svc.encode_prompt(messages, tools, kwargs))


if __name__ == "__main__":
    unittest.main()
