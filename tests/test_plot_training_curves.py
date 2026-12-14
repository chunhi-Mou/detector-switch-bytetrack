"""Kiem tra plot_training_curves.py tren cay ket qua gia: doc results.csv Ultralytics va per_epoch cua D-FINE, ve hai hinh, bo qua thu muc __attempt trong hinh chinh.
Chay: python test_plot_training_curves.py   (khong can mang)
Vao: khong. Ra: in OK hoac loi cua unittest.
"""
import importlib.util
import json
import os
import tempfile
import unittest

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
spec = importlib.util.spec_from_file_location("ptc", os.path.join(HERE, "plot_training_curves.py"))
ptc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ptc)


def ultra(root, d, vals):
    p = os.path.join(root, d)
    os.makedirs(p, exist_ok=True)
    with open(os.path.join(p, "results.csv"), "w", encoding="utf-8") as f:
        f.write("epoch,metrics/mAP50-95(B)\n" + "".join(f"{i + 1},{v}\n" for i, v in enumerate(vals)))


class PlotTest(unittest.TestCase):
    def test_runs_and_figures(self):
        with tempfile.TemporaryDirectory() as t:
            ultra(t, "yolo11l.profA", [0.5, 0.7, 0.78])
            ultra(t, "rtdetrl.profB", [0.1, 0.6, 0.78])
            ultra(t, "rtdetrl.profB__attempt1", [0.1, 0.58, "nan"])
            os.makedirs(os.path.join(t, "dfinel.profA"))
            json.dump({"per_epoch": [{"epoch": 0, "ap50_95": 0.77}, {"epoch": 1, "ap50_95": 0.8}]}, open(os.path.join(t, "dfinel.profA", "info.json"), "w"))
            runs = ptc.find_runs(t)
            self.assertEqual(sorted(runs), ["dfinel", "rtdetrl", "yolo11l"])             # __attempt khong vao hinh chinh
            self.assertEqual(runs["dfinel"][0], [1, 2])
            out = os.path.join(t, "out")
            self.assertEqual(ptc.main(["--root", t, "--out-dir", out]), 0)
            for fn in ("training_curves.png", "rtdetrl_attempts.png"):
                self.assertGreater(os.path.getsize(os.path.join(out, fn)), 2000)

    def test_empty_root_fails_and_no_attempt_skips_second_figure(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(ptc.main(["--root", t, "--out-dir", os.path.join(t, "o")]), 1)
            ultra(t, "yolo11l.profA", [0.5, 0.6])
            self.assertEqual(ptc.main(["--root", t, "--out-dir", os.path.join(t, "o")]), 0)
            self.assertFalse(os.path.exists(os.path.join(t, "o", "rtdetrl_attempts.png")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
