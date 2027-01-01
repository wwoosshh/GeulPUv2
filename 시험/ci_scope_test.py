"""Regression checks for CI selection. Runs offline on both platforms."""
import importlib.util
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("ci_scope", Path(__file__).with_name("ci_scope.py"))
scope = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scope)
BASE, HEAD, MERGE, TREE = (c * 40 for c in "abcd")


class ScopeTest(unittest.TestCase):
    def test_docs_and_machine_inputs(self):
        docs = ["README.ko.md", "문서/개발.md", "docs/versions.md", "docs/img/readme/card.svg"]
        self.assertEqual(scope.classify(docs), "docs")
        for path in ("docs/cli.md", "문서/바뀐것.d/fix.md", "계약/계약.md", "experiments/a.md",
                     "엔진/gguf.gl", "도구/doc_versions.py", "앱/판.gl", "unknown.bin"):
            self.assertEqual(scope.classify(docs + [path]), "build", path)
        for path in scope.MODULES + ("커널/생성.gl", "백엔드/도구.gl"):
            self.assertEqual(scope.classify(docs + [path]), "modules", path)

    def test_manual_or_missing_base(self):
        for ref in (None, "", "0" * 40, "invalid"):
            self.assertEqual(scope.plan(ref, ""), ("modules", ""))

    def test_proof(self):
        run = {"event": "pull_request", "display_title": f"CI #2 · {BASE} · {MERGE}", "conclusion": "success",
               "head_sha": HEAD, "pull_requests": [], "html_url": "test"}
        commit = {"sha": MERGE, "tree": {"sha": TREE}, "parents": [{"sha": BASE}, {"sha": HEAD}]}
        with patch.object(scope, "api", side_effect=lambda p: commit if p.startswith("git/") else {"workflow_runs": [run]}):
            self.assertEqual(scope.verified(BASE, "2"), (HEAD, TREE, "test"))
            self.assertIsNone(scope.verified(BASE, "3"))
            self.assertIsNone(scope.verified("e" * 40, "2"))
            for key, value in (("conclusion", "failure"), ("event", "push"), ("display_title", "old title")):
                with patch.dict(run, {key: value}):
                    self.assertIsNone(scope.verified(BASE, ""))
            commit["parents"].reverse()
            self.assertIsNone(scope.verified(BASE, ""))

    def test_reuse_and_fallback(self):
        with patch.object(scope, "verified", return_value=(HEAD, TREE, "test")) as verified, patch.object(scope, "git") as git:
            git.side_effect = ["커널/a.gl", TREE]
            self.assertEqual(scope.plan(BASE, ""), ("verified", BASE))
            git.side_effect = ["커널/a.gl", "different"]
            self.assertEqual(scope.plan(BASE, ""), ("modules", BASE))
            git.side_effect = ["커널/a.gl", "different", TREE, "README.md"]
            self.assertEqual(scope.plan(BASE, "2"), ("docs", HEAD))
            git.side_effect = ["커널/a.gl", "different", "unverified"]
            self.assertEqual(scope.plan(BASE, "2"), ("modules", BASE))
            verified.side_effect = subprocess.TimeoutExpired("gh", 10)
            git.side_effect = ["커널/a.gl"]
            self.assertEqual(scope.plan(BASE, "2"), ("modules", BASE))


if __name__ == "__main__":
    unittest.main()
