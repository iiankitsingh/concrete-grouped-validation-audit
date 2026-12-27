"""Private-copy controls; complete report tests require local input paths."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import verify_saved_aggregate as verifier


class SourceMetadataControls(unittest.TestCase):
    def test_first_copy_and_repeated_input_counts(self):
        a=(1.,2.,3.,4.,5.,6.,7.,28.,12.)
        b=(*a[:-1],13.)
        c=(*a[:7],56.,14.)
        _,_,ids,stats=verifier.source_metadata([a,a,b,c])
        self.assertEqual(ids,{0,2,3})
        self.assertEqual(stats["exact_duplicate_copies"],1)
        self.assertEqual(stats["repeated_input_groups_with_different_targets"],1)
        self.assertEqual(stats["rows_in_repeated_input_groups"],3)
        self.assertEqual(stats["recipes_measured_at_multiple_ages"],1)

    def test_exact_metadata_count_types(self):
        with self.assertRaisesRegex(ValueError,"Incorrect"):
            verifier.exact(True,1,"count")


class SavedAggregateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.environ.get("CONCRETE_SOURCE_ZIP") or not os.environ.get("CONCRETE_SAVED_RESULTS"):
            raise unittest.SkipTest("Set CONCRETE_SOURCE_ZIP and CONCRETE_SAVED_RESULTS to existing exact source and complete local report")
        cls.source=Path(os.environ["CONCRETE_SOURCE_ZIP"])
        cls.results=Path(os.environ["CONCRETE_SAVED_RESULTS"])
        # Deliberately do not skip if explicit supplied paths are wrong.
        if not cls.source.is_file() or not cls.results.is_dir(): raise FileNotFoundError("Local source or report path not found")

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out=Path(self.temp.name)
        for name in ("metrics.json","predictions.csv","dedup_predictions.csv"):
            shutil.copyfile(self.results/name,self.out/name)

    def edit_json(self,change):
        p=self.out/"metrics.json"; report=json.loads(p.read_text()); change(report);p.write_text(json.dumps(report))

    def edit_csv(self,name,change):
        p=self.out/name
        with p.open(newline="",encoding="utf-8") as f:
            reader=csv.DictReader(f);rows=list(reader);fields=reader.fieldnames
        change(rows)
        with p.open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");writer.writeheader();writer.writerows(rows)

    def fails(self,message):
        with self.assertRaisesRegex(ValueError,message): verifier.verify(self.source,self.out)

    def test_complete_report_read_only(self):
        before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in self.out.iterdir()}
        valid=verifier.verify(self.source,self.out)
        self.assertEqual(valid,dict(source_rows=1030,dedup_source_rows=1005,primary_rows=9270,dedup_rows=3015,fold_keys=60,model_metric_groups=60,bootstrap_contrasts=8))
        self.assertEqual(before,{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in self.out.iterdir()})

    def test_extra_dedup_protocol_row(self):
        self.edit_csv("dedup_predictions.csv",lambda r:r.append(dict(r[0],seed="199",protocol="unassigned")))
        self.fails("Unexpected protocol row: dedup_predictions.csv")

    def test_duplicate_dedup_row(self):
        self.edit_csv("dedup_predictions.csv",lambda r:r.__setitem__(-1,r[0].copy()))
        self.fails("Duplicate protocol row: dedup_predictions.csv")

    def test_missing_primary_row(self):
        self.edit_csv("predictions.csv",lambda r:r.pop())
        self.fails("Incomplete protocol coverage: predictions.csv")

    def test_wrong_fold_key(self):
        self.edit_csv("dedup_predictions.csv",lambda r:r[0].update(fold="5"))
        self.fails("Unexpected protocol row: dedup_predictions.csv")

    def test_missing_dedup_report_protocol(self):
        self.edit_json(lambda r:r["dedup_sensitivity"].pop("recipe"))
        self.fails("Missing or unexpected dedup fields")

    def test_missing_model_metric(self):
        self.edit_json(lambda r:r["repeat_metrics"]["41"]["row"]["metrics"].pop("mean"))
        self.fails("Missing or unexpected model metrics: seed 41/row fields")

    def test_missing_repeat_seed(self):
        self.edit_json(lambda r:r["repeat_metrics"].pop("83"))
        self.fails("Missing or unexpected repeat seed fields")

    def test_source_metadata_count(self):
        self.edit_json(lambda r:r.update(dedup_rows=1004))
        self.fails("Incorrect source/version metadata/dedup_rows")

    def test_wrong_overlap_metadata(self):
        self.edit_json(lambda r:r["dedup_sensitivity"]["recipe"].update(recipe_seen_fraction=.5))
        self.fails("Numerical mismatch: recipe overlap fraction: dedup/recipe")

    def test_wrong_fold_size_set(self):
        self.edit_json(lambda r:r["primary"]["row"].update(fold_test_sizes=[1]))
        self.fails("Incorrect fold-test-size metadata: primary/row")

    def test_wrong_bootstrap_cluster_count(self):
        self.edit_json(lambda r:r["bootstrap"]["input"]["mean"].update(recipe_clusters=427))
        self.fails("Incorrect bootstrap cluster count/input/mean")

    def test_wrong_bootstrap_ci_cardinality(self):
        self.edit_json(lambda r:r["bootstrap"]["input"]["mean"]["ci"].pop())
        self.fails("Bootstrap CI length/input/mean")

    def test_wrong_numeric_metric(self):
        self.edit_json(lambda r:r["primary"]["row"]["metrics"]["mean"].update(mae=0.))
        self.fails("Numerical mismatch: primary/row/mean/mae")

    def test_wrong_protocol_metadata(self):
        self.edit_json(lambda r:r.update(protocol_sha256="0"*64))
        self.fails("Incorrect source/version metadata/protocol_sha256")

    def test_changed_source_archive(self):
        p=self.out/"source.zip";p.write_bytes(self.source.read_bytes()+b"test")
        with self.assertRaisesRegex(ValueError,"Original source archive hash mismatch"):
            verifier.verify(p,self.out)


if __name__=="__main__": unittest.main()
