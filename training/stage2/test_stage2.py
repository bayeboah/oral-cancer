"""Offline integrity, aggregation and failure-path tests. No model weights required."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import os
os.environ.setdefault("QUALITY_RUNS", str(Path(__file__).resolve().parents[2] / "results/quality"))
import evaluate as e
import report as r


class StageTwo(unittest.TestCase):
    def test_mapping(self):
        self.assertEqual(
            {e.model_key(i) for i in range(1, 55)},
            {k for k in e.LOCK if k.endswith(".pth")},
        )
        self.assertEqual(len(set(e.VIEWS)), 26)
        self.assertEqual([e.task(i)[2:] for i in range(1, 55, 9)], [(1, 1)] * 6)
        for i in (0, 55):
            with self.assertRaises(ValueError):
                e.task(i)

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "bad"
            with self.assertRaises(FileNotFoundError):
                e.checked(f, "wrong")
            e.atomic(f, b"changed")
            with self.assertRaises(ValueError):
                e.checked(f, e.sha(b"original"))
            with patch.object(e, "OUT", Path(t)):
                p, c = e.paths(1)
                e.atomic(
                    c,
                    e.json.dumps(
                        dict(identity=e.identity(1), sha256="incorrect")
                    ).encode(),
                )
                e.atomic(p, b"corrupt")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    e.verified(1)
        with self.assertRaisesRegex(ValueError, "Replay failed"):
            e.replay(pd.DataFrame({"ref": [1.0]}), {"ref": np.array([0.0])})

    def test_resume_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(e, "OUT", Path(tmp)):
            for i in (1, 10):
                if not (e.RUNS / e.model_key(i)).exists():
                    continue
                _, _, df, old = e.inputs(i, load=False)
                for name in e.VIEWS:
                    df[name] = old.get(name, old["ref"])
                p, c = e.paths(i)
                raw = df.to_csv(index=False, float_format="%.12g").encode()
                e.atomic(p, raw)
                e.atomic(
                    c,
                    e.json.dumps(
                        dict(identity=e.identity(i), sha256=e.sha(raw))
                    ).encode(),
                )
                self.assertEqual(len(e.verified(i)[0]), len(df))
                with patch.object(e, "identity", return_value={}):
                    with self.assertRaisesRegex(ValueError, "Stale"):
                        e.verified(i)
                e.atomic(p, raw + b"bad")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    e.verified(i)

    def test_report(self):
        # The real historical predictions supply replay columns. Synthetic copies of
        # those columns exercise new views only in a disposable test directory.
        def fixture(i):
            _, d, _, _ = e.task(i)
            _, _, df, old = e.inputs(i, load=False)
            df["stratum"] = 100 if d == "alexandria" else 1280
            df["marked"] = int(d == "alexandria")
            for view in e.VIEWS:
                df[view] = old.get(
                    view, old["main_ref" if view.startswith("main_") else "ref"]
                )
            return df, e.replay(df, old)

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            r, "OUT", Path(tmp)
        ), patch.object(r, "verified", fixture):
            r.report(50)
            with r.zipfile.ZipFile(Path(tmp) / "stage2_report.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(len(pd.read_csv(z.open("replication.csv"))), 270)
                q = pd.read_csv(z.open("bootstrap.csv"))
                x = q.query(
                    "subset=='all' and kind=='retention_did' and view=='main_ref' and metric=='auc' and arm_or_pair=='proposed minus reference_only'"
                )
                self.assertEqual(len(x), 2)
                # Stage 2 deliberately uses main draw zero only.
                self.assertTrue((x.estimate > 0).all())
                a = pd.read_csv(z.open("summary.csv"))
                v = a.query(
                    "subset=='all' and arm=='proposed' and view=='both'"
                ).sort_values("dataset")
                np.testing.assert_allclose(v.auc, [0.847351, 0.748662], atol=1e-6)
                np.testing.assert_allclose(
                    v.sensitivity, [0.347628, 0.195272], atol=1e-6
                )
                print("Matched all-run low-light AUC and sensitivity")


if __name__ == "__main__":
    unittest.main()
