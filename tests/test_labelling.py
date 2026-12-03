import unittest

import pandas as pd

from tests import _path  # noqa: F401

from preprocess import label_patient


def patient(values: list[int]) -> pd.DataFrame:
    timestamps = pd.date_range('2020-01-01 00:00', periods=len(values), freq='15min')
    return pd.DataFrame({
        'Patient_ID': 'P1',
        'Measurement_date': timestamps.strftime('%Y-%m-%d'),
        'Measurement_time': timestamps.strftime('%H:%M:%S'),
        'Measurement': values,
    })


class LabellingTest(unittest.TestCase):

    def test_any_within_horizon(self):
        #        0    1    2    3    4    5    6    7    8    9
        values = [100, 100, 100, 100, 190, 100, 100, 100, 60, 100]
        labeled = label_patient(patient(values), horizon_steps=4)
        target = labeled['target_any_within_t'].tolist()
        # rows 0-3 see the 190 within the next 4 rows; rows 4-5 see the 60
        self.assertEqual(target[:4], ['hyper'] * 4)
        self.assertEqual(target[4:6], ['hypo'] * 2)
        # the last 4 rows have no label
        self.assertTrue(labeled['target_any_within_t'].iloc[6:].isna().all())
        self.assertEqual(labeled['current_class'].tolist()[4], 'hyper')
        self.assertEqual(labeled['target_point_t'].tolist()[4], 'hypo')

    def test_hypo_has_priority_over_hyper(self):
        values = [100, 200, 50, 100, 100, 100]
        labeled = label_patient(patient(values), horizon_steps=2)
        self.assertEqual(labeled['target_any_within_t'].tolist()[0], 'hypo')
        self.assertEqual(labeled['future_hyper_within_t'].tolist()[0], 1.0)

    def test_normal(self):
        values = [100, 120, 130, 110, 100, 90]
        labeled = label_patient(patient(values), horizon_steps=2)
        self.assertEqual(labeled['target_any_within_t'].tolist()[:4], ['normal'] * 4)
        self.assertEqual(labeled['target_any_within_t'].isna().sum(), 2)


if __name__ == '__main__':
    unittest.main()
