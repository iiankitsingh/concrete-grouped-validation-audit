import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from study import design
from audit import audit

ROOT=Path(__file__).resolve().parent
SOURCE=os.environ.get("MATCHED_CONCRETE_SOURCE")
DETAILS=os.environ.get("MATCHED_CONCRETE_DETAILS")

class TestDesign(unittest.TestCase):
    def test_frozen_protocol(self):
        assert hashlib.sha256((ROOT/"PROTOCOL.md").read_bytes()).hexdigest()==(ROOT/"PROTOCOL.sha256").read_text().split()[0]

    def test_toy_equal_train_and_unseen_test_age(self):
        d=np.array([[g,float(g+1),0,0,0,0,0,age,10] for g in range(13) for age in (7,28,28)])
        for seed in (17,41,83):
            f=list(design(d,seed))
            self.assertEqual(len(f),5)
            self.assertEqual(sum(a["eligible"] for a in f),13)
            for a in f:
                self.assertEqual(len(set(map(len,a["train"].values()))),1)
                for train in a["train"].values(): self.assertFalse(set(train)&set(a["test"]))
                self.assertFalse({tuple(d[i,:8]) for i in a["test"]}&{tuple(d[i,:8]) for i in a["exposure"]})
                self.assertEqual({d[i,0] for i in a["test"]},{d[i,0] for i in a["exposure"]})

@unittest.skipUnless(SOURCE and DETAILS,"Set MATCHED_CONCRETE_SOURCE and MATCHED_CONCRETE_DETAILS for local-report controls.")
class TestSavedEvidence(unittest.TestCase):
    def check(self,details,results):
        return audit(Path(SOURCE),Path(details),Path(results))

    def test_complete_audit(self):
        r=self.check(DETAILS,ROOT/"results.json")
        self.assertEqual((r["folds"],r["matched_recipe_records"],r["matched_test_rows"],r["predictions"]),(15,546,568,6816))

    def test_corrupt_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bad.json";x=json.loads(Path(DETAILS).read_text())
            x["manifests"][0]["train"]["exposed"].append(x["manifests"][0]["test"][0]);p.write_text(json.dumps(x))
            with self.assertRaises(AssertionError):self.check(p,ROOT/"results.json")

    def test_missing_prediction(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bad.json";x=json.loads(Path(DETAILS).read_text())
            x["predictions"].pop();p.write_text(json.dumps(x))
            with self.assertRaises(AssertionError):self.check(p,ROOT/"results.json")

    def test_tampered_target(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bad.json";x=json.loads(Path(DETAILS).read_text())
            x["predictions"][0]["actual"]+=1;p.write_text(json.dumps(x))
            with self.assertRaises(AssertionError):self.check(p,ROOT/"results.json")

    def test_tampered_metric(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bad.json";x=json.loads((ROOT/"results.json").read_text())
            x["pooled"]["hgb"]["contrast_group_mae"]+=1;p.write_text(json.dumps(x))
            with self.assertRaises(AssertionError):self.check(DETAILS,p)

if __name__=="__main__":unittest.main()
