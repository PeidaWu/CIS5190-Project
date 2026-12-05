"""Regression checks for direct CSV and old/new starter ZIP layouts."""
from pathlib import Path
import tempfile
import unittest
import zipfile
import pandas as pd
from run_analysis import read_starter


class StarterInputs(unittest.TestCase):
    def test_csv_and_zip_layouts_are_equivalent(self):
        source = Path(__file__).resolve().parents[1] / 'inputs/url_train.csv'
        expected = read_starter(csv_path=source)
        self.assertEqual(len(expected), 4800)
        with tempfile.TemporaryDirectory() as tmp:
            for member in ['url_train.csv', 'starter/url_train.csv']:
                archive = Path(tmp) / 'starter.zip'
                with zipfile.ZipFile(archive, 'w') as z:
                    z.writestr(member, source.read_bytes())
                    z.writestr('__MACOSX/url_train.csv', b'not data')
                pd.testing.assert_frame_equal(expected, read_starter(zip_path=archive))

    def test_ambiguous_zip_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / 'starter.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr('a/url_train.csv', 'url\n/a\n')
                z.writestr('b/url_train.csv', 'url\n/b\n')
            with self.assertRaises(ValueError):
                read_starter(zip_path=archive)

    def test_missing_url_column_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / 'bad.csv'
            csv.write_text('wrong\nvalue\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                read_starter(csv_path=csv)


if __name__ == '__main__':
    unittest.main()
