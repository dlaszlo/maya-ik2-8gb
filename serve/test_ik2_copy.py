import json
import unittest

from serve import ik2_copy


class Tok:
    """one id a character, for the test"""
    def encode(self, s, parse_special=False):
        return [ord(c) for c in s]


class Pieces(unittest.TestCase):
    def test_a_tool_result_escaped_and_a_call_raw(self):
        msgs = [{"role": "user", "content": "edit it"},
                {"role": "assistant", "tool_calls": [{"function": {"name": "read", "arguments": {"path": "a.py"}}}]},
                {"role": "tool", "content": 'x = "1"\nprint(x)\n'},
                {"role": "assistant", "tool_calls": [{"function": {"name": "edit", "arguments":
                    json.dumps({"path": "a.py", "edits": [{"oldText": 'x = "1"\n', "newText": "x = 2\n"}]})}}]}]
        self.assertEqual(ik2_copy.pieces(msgs), ["a.py", 'x = \\"1\\"\\nprint(x)\\n', "a.py", 'x = "1"\n', "x = 2\n"])

    def test_parts_and_nothing(self):
        self.assertEqual(ik2_copy.pieces([{"role": "tool", "content": [{"type": "text", "text": "a\tb"}]}]), ["a\\tb"])
        self.assertEqual(ik2_copy.pieces([{"role": "user", "content": "hi"}, {"role": "tool", "content": ""}]), [])

    def test_ids_apart_and_memo(self):
        src = ik2_copy.CopySource()
        msgs = [{"role": "tool", "content": "ab"}, {"role": "tool", "content": "c\n"}]
        self.assertEqual(src.ids(Tok(), msgs), [97, 98, -1, 99, 92, 110, -1])
        self.assertEqual(set(src.memo), {"ab", "c\\n"})
        src.ids(Tok(), msgs[:1])
        self.assertEqual(set(src.memo), {"ab"})


class GenKeys(unittest.TestCase):
    """the GEN line carries copy_src only when the engine said copy_src=1 in its INFO line (parsed as an int)"""
    def keys(self, info, sampling):
        from types import SimpleNamespace
        from serve.server import StrataEngine
        eng = SimpleNamespace(info=info, sampling_keys=StrataEngine.sampling_keys)
        return StrataEngine.request_sampling_keys(eng, sampling)

    def test_sent_when_asked(self):
        self.assertIn(" copy_src=5,6,-1,7", self.keys({"engine_kind": "ik2", "copy_src": 1}, {"_copy_src": [5, 6, -1, 7]}))

    def test_not_sent(self):
        self.assertNotIn("copy_src", self.keys({"engine_kind": "ik2"}, {"_copy_src": [5, 6]}))
        self.assertNotIn("copy_src", self.keys({"engine_kind": "ik2", "copy_src": 1}, {}))


if __name__ == "__main__":
    unittest.main()
