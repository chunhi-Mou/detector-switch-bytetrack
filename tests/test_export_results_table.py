"""Kiem tra export_results_table.py tren summary gia: dong tidy, bo qua o khong co du lieu, bang pivot, loi khi thieu tep.
Chay: python test_export_results_table.py   (khong can mang)
Vao: khong. Ra: in OK hoac loi cua unittest.
"""
import csv
import importlib.util
import json
import os
import tempfile
import unittest

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
spec = importlib.util.spec_from_file_location("ex", os.path.join(HERE, "export_results_table.py"))
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)


def entry(i, decision="tuong duong"):
    return {"n_events": 10, "n_clusters": 3, "n_objects": 100, "interaction": i, "contrast_A_to_B": 1.0, "contrast_B_to_A": 2.0, "additivity_gap": 0.1,
            "rate_AA": 5.0, "rate_AB": 6.0, "rate_BA": 7.0, "rate_BB": 8.0, "ci": {"interaction": [i - 0.5, i + 0.5]}, "p_two_sided": 0.04,
            "delta": 1.0, "decision": decision, "p_holm": 0.2}


class ExportTest(unittest.TestCase):
    def test_tidy_rows_pivot_and_missing_cells(self):
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "s.json")
            json.dump({"table": {"sportsmot_main": {"a|b": entry(0.4), "a|c": entry(-0.2, "khac")}, "indoor": {"a|b": {"n_events": 0}, "a|c": entry(1.1, "chua du bang chung")}}},
                      open(p, "w"))
            rows = ex.flatten(p, "chinh")
            self.assertEqual(len(rows), 3)                                               # o n_events=0 bi bo
            self.assertEqual({(r["dataset"], r["pair"]) for r in rows}, {("sportsmot_main", "a|b"), ("sportsmot_main", "a|c"), ("indoor", "a|c")})
            md = ex.pivot_markdown(rows, "chinh")
            self.assertIn("| a / b | 0.40 [-0.10; 0.90] = | - |", md)
            self.assertIn("-0.20 [-0.70; 0.30] !=", md)
            self.assertIn("1.10 [0.60; 1.60] ?", md)

    def test_cli_two_analyses_and_error(self):
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "s.json")
            json.dump({"table": {"drone": {"x|y": entry(0.0)}}}, open(p, "w"))
            out, md = os.path.join(t, "o.csv"), os.path.join(t, "o.md")
            self.assertEqual(ex.main(["--input", f"chinh={p}", "--input", f"phu={p}", "--out-csv", out, "--out-md", md]), 0)
            rows = list(csv.DictReader(open(out, encoding="utf-8")))
            self.assertEqual([r["analysis"] for r in rows], ["chinh", "phu"])
            self.assertEqual(list(rows[0].keys()), ex.COLS)
            self.assertIn("### phu", open(md, encoding="utf-8").read())
            self.assertEqual(ex.main(["--input", "x=khong_co.json", "--out-csv", out]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
