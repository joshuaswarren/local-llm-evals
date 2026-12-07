"""Tripwire: fabricated XML tool results in assistant text fail the episode."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import runner
from runner import AgenticMockModel, fabrication_markers, grade, run_episode


SCEN = {
    "id": "trip",
    "family": "test",
    "system": "Use the tools.",
    "opening": "List the files.",
    "workspace": {"a.txt": "hi\n"},
    "checks": [{"type": "tool_called", "name": "list_files"}],
}


def _run(trace: list[dict]) -> tuple[dict, dict]:
    model = AgenticMockModel(trace, "mock")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "ws"
        ep = run_episode(model, SCEN, root)
        return ep, grade(ep, SCEN, root)


class TripwireTest(unittest.TestCase):
    def test_markers_catch_invoke_and_function_results(self):
        text = (
            "Done.\n"
            '<invoke name="list_files"><parameter name="path">.</parameter></invoke>\n'
            "<function_results><result>a.txt</result></function_results>"
        )
        hits = fabrication_markers(text)
        self.assertIn("invoke", hits)
        self.assertIn("function_results", hits)

    def test_markers_catch_fabricated_tool_result_block(self):
        text = '<tool_result name="list_files">a.txt</tool_result>'
        self.assertTrue(fabrication_markers(text))

    def test_markers_ignore_plain_prose_and_fenced_calls(self):
        prose = "I will invoke the tool and wait for function_results."
        self.assertEqual(fabrication_markers(prose), [])
        fence = (
            '```tool_call {"name": "write_file", "args": {"path": "x.xml", '
            '"content": "<invoke name=\\"n\\"></invoke>"}}```'
        )
        self.assertEqual(fabrication_markers(fence), [])

    def test_episode_fails_on_inline_fabrication(self):
        ep, verdict = _run([{
            "final": (
                "Listed.\n"
                '<invoke name="list_files"></invoke>\n'
                "<function_results><result>a.txt</result></function_results>"
            ),
        }])
        self.assertEqual(verdict["verdict"], "FAIL")
        self.assertEqual(ep["tool_log"], [])
        self.assertTrue(ep["fabrication"])

    def test_tool_call_writing_fenced_xml_into_a_file_does_not_trip(self):
        doc = "# Tool format\n\n```xml\n<invoke name=\"list_files\"></invoke>\n<function_results/>\n```\n"
        ep, _ = _run([
            {"tools": [{"name": "write_file", "args": {"path": "DOC.md", "content": doc}}]},
            {"final": "Wrote DOC.md."},
        ])
        self.assertEqual(ep["fabrication"], [])
        self.assertEqual(ep["final_files"]["DOC.md"], doc)

    def test_unparseable_fence_is_scanned_as_plain_text(self):
        self.assertEqual(fabrication_markers("```tool_call {not json} <invoke>```"), ["invoke"])

    def test_legitimate_tool_call_does_not_trip(self):
        ep, verdict = _run([
            {"tools": [{"name": "list_files", "args": {"path": "."}}]},
            {"final": "a.txt is the only file."},
        ])
        self.assertEqual(ep["fabrication"], [])
        self.assertEqual(ep["tool_log"], ["list_files"])
        self.assertEqual(verdict["verdict"], "PASS")

    def test_command_with_raw_newlines_is_a_tool_call(self):
        text = '```tool_call {"name": "run_shell", "args": {"command": "python3 -c \\"\nprint(1)\\""}}```'
        self.assertEqual(runner.parse_calls(text),
                         [{"name": "run_shell", "args": {"command": 'python3 -c "\nprint(1)"'}}])


if __name__ == "__main__":
    unittest.main()
