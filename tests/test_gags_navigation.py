"""Navigation regression tests; no Streamlit server or database needed.

Run from the GAGS project root:
    python -m unittest discover -s tests -p test_gags_navigation.py -v
"""
import ast
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

# Support test discovery from the project root and direct invocation.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gags_platform import navigation


def entries():
    return [entry for group in navigation.SECTIONS.values() for entry in group]


class NavigationTests(unittest.TestCase):
    def test_paths_and_titles_are_unique(self):
        rows = entries()
        self.assertEqual(len(rows), len({r[0] for r in rows}))
        self.assertEqual(len(rows), len({r[1] for r in rows}))
        self.assertEqual([r[0] for r in rows if r[2]], ["gags_platform/home_view.py"])
        self.assertEqual(navigation.missing_pages(ROOT), [])

    def test_exactly_one_scientific_entry(self):
        registered = {r[0] for r in entries()}
        self.assertIn("pages/04_GAGS_Scientific_Intelligence_Studio.py", registered)
        for name in ("00_AI_Investigation_Workbench.py",
                     "01_Model_Intelligence.py",
                     "02_Scientific_Investigation.py"):
            self.assertNotIn("pages/" + name, registered)
            self.assertTrue((ROOT / "gags_assurance" / "legacy" / name).is_file())

    def test_duplicate_economic_justice_not_registered(self):
        registered = {r[0] for r in entries()}
        self.assertIn("pages/11_Economic_Justice.py", registered)
        self.assertNotIn("pages/Economic_justice.py", registered)

    def test_existing_page_links_resolve(self):
        registered = {r[0] for r in entries()}
        home = ast.parse((ROOT / "gags_platform/home_view.py").read_text(encoding="utf-8"))
        for node in ast.walk(home):
            if isinstance(node, ast.keyword) and node.arg == "page" and isinstance(node.value, ast.Constant):
                self.assertIn(node.value.value, registered)
        scenarios = ast.parse((ROOT / "pages/05_Scenario_Library.py").read_text(encoding="utf-8"))
        for node in scenarios.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DOMAIN_META" for t in node.targets):
                mapping = ast.literal_eval(node.value)
                for row in mapping.values():
                    self.assertIn("pages/" + row["page"] + ".py", registered)
                break
        else:
            self.fail("Scenario Library domain links were not found")

        for path in ("pages/04_GAGS_Scientific_Intelligence_Studio.py",
                     "gags_vic/workflow/project_context.py"):
            tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "page_link" and node.args
                        and isinstance(node.args[0], ast.Constant)):
                    self.assertIn(node.args[0].value, registered)

    def test_router_calls_one_navigation_and_runs_selected_page(self):
        st = Mock(__version__="1.49.0")
        st.Page.side_effect = lambda path, **kw: (path, kw)
        selected = Mock()
        st.navigation.return_value = selected
        with patch.dict(sys.modules, {"streamlit": st}):
            navigation.run_navigation()
        st.navigation.assert_called_once()
        selected.run.assert_called_once_with()
        self.assertEqual(st.Page.call_count, len(entries()))
        self.assertEqual(st.navigation.call_args.kwargs, {"position": "sidebar"})
        self.assertEqual(list(st.navigation.call_args.args[0]), list(navigation.SECTIONS))

    def test_entry_points_delegate_to_same_router(self):
        for name in ("Home.py", "app.py", "GAGS.py"):
            module = ast.parse((ROOT / name).read_text(encoding="utf-8"))
            self.assertTrue(any(
                isinstance(n, ast.ImportFrom)
                and n.module == "gags_platform.navigation"
                and any(a.name == "run_navigation" for a in n.names)
                for n in module.body
            ), name)

    def test_old_streamlit_does_not_launch(self):
        st = Mock(__version__="1.36.0")
        with patch.dict(sys.modules, {"streamlit": st}):
            navigation.run_navigation()
        st.error.assert_called_once()
        st.stop.assert_called_once()
        st.navigation.assert_not_called()


if __name__ == "__main__":
    unittest.main()
