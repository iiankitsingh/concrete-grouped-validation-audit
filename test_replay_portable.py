import tempfile
import unittest
from pathlib import Path
from replay_portable import FILES, compare_outputs, historical_hashes, sha, status_code, validate_output

class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def outputs(self, first_values, second_values):
        first = self.directory / "one"; second = self.directory / "two"
        first.mkdir(); second.mkdir()
        for name, a, b in zip(FILES, first_values, second_values):
            (first / name).write_bytes(a); (second / name).write_bytes(b)
        return first, second

    def test_original_reference_manifest(self):
        root = Path(__file__).resolve().parent
        digests = historical_hashes(root / "REPLAY_HASHES.txt")
        self.assertEqual(set(digests),set(FILES))
        self.assertEqual(digests["metrics.json"],sha(root/"results"/"metrics.json"))

    def test_missing_reference_manifest_entry(self):
        p=self.directory/"hashes.txt"
        p.write_text("a"*64+"  results/metrics.json\n")
        with self.assertRaisesRegex(ValueError,"Missing"):historical_hashes(p)

    def test_local_repeat_can_pass_with_different_platform_reference(self):
        a,b=self.outputs([b"one",b"two",b"three"],[b"one",b"two",b"three"])
        reference={name:sha(a/name) for name in FILES}
        reference["metrics.json"]="a"*64  # alternate historical reference
        r=compare_outputs(a,b,reference)
        self.assertTrue(r["local_replay_exact"]);self.assertFalse(r["historical_linux_reference_exact"])
        self.assertEqual(status_code(r,False),0);self.assertEqual(status_code(r,True),2)

    def test_local_difference_fails_even_if_first_matches_reference(self):
        a,b=self.outputs([b"one",b"two",b"three"],[b"one",b"different",b"three"])
        r=compare_outputs(a,b,{name:sha(a/name) for name in FILES})
        self.assertFalse(r["local_replay_exact"]);self.assertTrue(r["historical_linux_reference_exact"])
        self.assertEqual(status_code(r,False),1)

    def test_exact_local_and_reference_match(self):
        a,b=self.outputs([b"one",b"two",b"three"],[b"one",b"two",b"three"])
        r=compare_outputs(a,b,{name:sha(a/name) for name in FILES})
        self.assertTrue(r["local_replay_exact"] and r["historical_linux_reference_exact"])
        self.assertEqual(status_code(r,True),0)

    def test_fresh_output_only(self):
        root=self.directory/"checkout";root.mkdir();(root/"results").mkdir();(root/"replay").mkdir()
        with self.assertRaisesRegex(ValueError,"outside"):validate_output(root/"results"/"new",root)
        with self.assertRaisesRegex(ValueError,"new output"):validate_output(root/"replay",root)
        self.assertEqual(validate_output(root/"replay"/"fresh",root),(root/"replay"/"fresh").resolve())
        self.assertEqual(validate_output(self.directory/"external",root),(self.directory/"external").resolve())
        (root/"replay"/"used").mkdir()
        with self.assertRaisesRegex(ValueError,"new output"):validate_output(root/"replay"/"used",root)

if __name__=="__main__":unittest.main()
