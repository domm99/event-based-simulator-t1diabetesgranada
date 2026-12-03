"""
End-to-end tests of the replay on a small synthetic cohort.
Run from the repository root with: python -m unittest discover -s tests -t .
"""
import glob
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tests import _path  # noqa: F401

from DT import DT
from main import build_simulator, prepare_output_dir, run_simulation
from preprocess import label_patient
from simulator import Event, EventQueue, Monitor
from SimulationConfig import experiment_folder_name, load_config, save_config


def write_synthetic_cohort(directory: Path, patients: int = 6, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    base = pd.Timestamp('2018-01-01 08:07:00')
    for index in range(patients):
        start = base + pd.Timedelta(days=int(rng.integers(0, 10)), minutes=int(rng.integers(0, 60)))
        days = int(rng.integers(5, 25))
        timestamps = pd.date_range(start, periods=days * 96, freq='15min')
        level = 110 + 15 * index
        walk = np.cumsum(rng.normal(0, 4, len(timestamps)))
        walk -= np.linspace(0, walk[-1], len(timestamps))
        daily = 60 * np.sin(np.arange(len(timestamps)) * 2 * np.pi / 96)
        glucose = np.clip(level + daily + walk, 40, 400).round().astype(int)
        df = pd.DataFrame({
            'Patient_ID': f'SYN{index:03d}',
            'Measurement_date': timestamps.strftime('%Y-%m-%d'),
            'Measurement_time': timestamps.strftime('%H:%M:%S'),
            'Measurement': glucose,
        })
        label_patient(df).to_csv(directory / f'SYN{index:03d}.csv', index=False)


class RecordingMonitor(Monitor):
    """Collects every DT update and checks that no data comes from the future."""

    def __init__(self, simulator, test: unittest.TestCase):
        super().__init__(simulator)
        self.test = test
        self.measurements = []
        self.labels = []
        self.sync_times = []
        self.last_sync_by_dt: dict[str, pd.Timestamp] = {}

    def on_event(self, event: Event) -> None:
        if event.event_type != 'SYNC':
            return
        self.sync_times.append(event.time)
        for dt_id, update in self._simulator.state.last_updates.items():
            previous = self.last_sync_by_dt.get(dt_id)
            measurements = update.measurements
            self.test.assertTrue((measurements['timestamp'] <= event.time).all())
            if previous is not None:
                self.test.assertTrue((measurements['timestamp'] > previous).all())
            self.test.assertTrue((update.labels['label_observed_at'] <= event.time).all())
            self.last_sync_by_dt[dt_id] = event.time
            self.measurements.append(measurements.assign(dt_id=dt_id))
            self.labels.append(update.labels.assign(dt_id=dt_id, received_at=event.time))


class ReplayTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.data_dir = cls.root / 'patients'
        cls.data_dir.mkdir()
        write_synthetic_cohort(cls.data_dir)
        cls.raw = pd.concat(
            [pd.read_csv(path) for path in sorted(glob.glob(str(cls.data_dir / '*.csv')))],
            ignore_index=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def make_config(self, **values):
        overrides = {
            'data_folder': str(self.data_dir),
            'data_export_path': str(self.root / 'results'),
            'number_of_hospitals': 3,
            'overwrite': True,
            **values,
        }
        return load_config(overrides=[f'{key}={self.toml(value)}' for key, value in overrides.items()])

    @staticmethod
    def toml(value):
        if isinstance(value, bool):
            return 'true' if value else 'false'
        if isinstance(value, str):
            return f'"{value}"'
        if isinstance(value, dict):
            return '{ ' + ', '.join(f'{key} = {value[key]}' for key in value) + ' }'
        return str(value)

    def replay(self, **values):
        config = self.make_config(**values)
        exp_folder = experiment_folder_name(config)
        output_dir = Path(config.data_export_path) / exp_folder
        prepare_output_dir(output_dir, overwrite=True)
        simulator = build_simulator(0, exp_folder, config)
        recorder = RecordingMonitor(simulator, self)
        simulator.start()
        return simulator, recorder, output_dir

    def assert_complete_replay(self, simulator, recorder):
        measurements = pd.concat(recorder.measurements, ignore_index=True)
        labels = pd.concat(recorder.labels, ignore_index=True)
        # Every measurement is received exactly once
        self.assertEqual(len(measurements), len(self.raw))
        self.assertFalse(measurements.duplicated(['dt_id', 'timestamp']).any())
        # Every label is received exactly once (the last 4 rows of a patient have none)
        self.assertEqual(len(labels), self.raw['target_any_within_t'].notna().sum())
        self.assertFalse(labels.duplicated(['dt_id', 'timestamp']).any())
        # Every patient was activated and deactivated
        self.assertEqual(len(simulator.dts), self.raw['Patient_ID'].nunique())
        self.assertEqual(simulator.state.active_patients, set())
        self.assertEqual(recorder.sync_times[-1], simulator.ending_time)
        self.assertEqual(recorder.sync_times, sorted(recorder.sync_times))

    def test_daily_replay_delivers_every_measurement_once(self):
        simulator, recorder, _ = self.replay()
        self.assert_complete_replay(simulator, recorder)
        # Daily synchronisations aligned to midnight (except the final one)
        self.assertTrue(all(time == time.normalize() for time in recorder.sync_times[:-1]))

    def test_unaligned_interval_and_iid_split(self):
        simulator, recorder, _ = self.replay(sync_interval='7h', iid=True)
        self.assert_complete_replay(simulator, recorder)

    def test_labels_are_observable_only_after_the_horizon(self):
        simulator, recorder, _ = self.replay(sync_interval='15min')
        self.assert_complete_replay(simulator, recorder)
        labels = pd.concat(recorder.labels, ignore_index=True)
        # Measurements every 15 min, horizon of 4 rows: a label is known 60 min
        # after its measurement and is received at the first sync after that
        delay = labels['received_at'] - labels['timestamp']
        self.assertTrue((delay >= pd.Timedelta(minutes=60)).all())
        self.assertTrue((delay < pd.Timedelta(minutes=75)).all())

    def test_dta_local_data_set(self):
        simulator, _, _ = self.replay(retain_inactive_patient_data=True)
        total = sum(len(dta.measurements()) for dta in simulator.dtas.values())
        self.assertEqual(total, len(self.raw))
        for dta_id, dta in simulator.dtas.items():
            self.assertEqual(dta.active_dts, [])
            self.assertEqual(len(dta.registered_dts), simulator.dta_population_size(dta_id))
            data = dta.labeled_measurements()
            if not data.empty:
                self.assertTrue(data['dt_id'].map(simulator.dta_id_for_dt).eq(dta_id).all())

    def test_outputs_and_caps(self):
        config = self.make_config(iid=True, hospital_patient_caps={'Hospital-0': 1})
        exp_folder = experiment_folder_name(config)
        output_dir = Path(config.data_export_path) / exp_folder
        prepare_output_dir(output_dir, overwrite=True)
        save_config(config, output_dir)
        run_simulation(0, exp_folder, config)

        saved = json.loads((output_dir / 'config.json').read_text())
        self.assertEqual(saved['config']['sync_interval'], '1D')
        mapping = pd.read_csv(output_dir / 'hospital_patient_mapping_seed_0.csv')
        self.assertEqual((mapping['hospital_id'] == 'Hospital-0').sum(), 1)
        self.assertEqual(len(mapping), self.raw['Patient_ID'].nunique())
        log = pd.read_csv(output_dir / 'replay_log-seed_0.csv')
        self.assertEqual(log['new_measurements'].sum(), len(self.raw))
        self.assertEqual(
            log[['new_labels_hypo', 'new_labels_normal', 'new_labels_hyper']].sum().sum(),
            log['new_labels'].sum(),
        )
        self.assertEqual(log.groupby('time').size().unique().tolist(), [3])

    def test_custom_events_from_a_monitor(self):
        config = self.make_config()
        exp_folder = experiment_folder_name(config)
        prepare_output_dir(Path(config.data_export_path) / exp_folder, overwrite=True)
        simulator = build_simulator(0, exp_folder, config)
        handled = []

        class WeeklyCheck(Monitor):
            def on_start(self):
                self._simulator.schedule_event(Event(
                    time=self._simulator.starting_time + pd.Timedelta(days=7),
                    priority=3,
                    event_type='CHECK',
                ))

        simulator.register_handler('CHECK', lambda event: handled.append(
            (event.time, simulator.state.last_sync_time, len(simulator.state.active_patients))
        ))
        WeeklyCheck(simulator)
        simulator.start()
        self.assertEqual(len(handled), 1)
        check_time, last_sync_time, _ = handled[0]
        self.assertLessEqual(last_sync_time, check_time)

    def test_refuses_non_empty_output_folder(self):
        output_dir = self.root / 'results' / 'not-empty'
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / 'old.csv').write_text('x\n1\n')
        with self.assertRaises(RuntimeError):
            prepare_output_dir(output_dir, overwrite=False)
        prepare_output_dir(output_dir, overwrite=True)
        self.assertEqual(list(output_dir.iterdir()), [])


class DTTest(unittest.TestCase):

    def test_sync_skips_rows_without_label_and_never_goes_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            timestamps = pd.date_range('2020-01-01 00:00', periods=8, freq='15min')
            path = Path(tmp) / 'P1.csv'
            pd.DataFrame({
                'Patient_ID': 'P1',
                'Measurement_date': timestamps.strftime('%Y-%m-%d'),
                'Measurement_time': timestamps.strftime('%H:%M:%S'),
                'Measurement': [100] * 8,
                'target_any_within_t': ['normal', None, 'normal', 'normal', 'normal', 'normal', None, None],
            }).to_csv(path, index=False)
            dt = DT('P1', str(path), 'target_any_within_t', label_horizon_steps=2)

            first = dt.sync(timestamps[3])  # rows 0-3 acquired, labels of rows 0-1 known
            self.assertEqual(len(first.measurements), 4)
            self.assertEqual(first.labels['timestamp'].tolist(), [timestamps[0]])
            second = dt.sync(timestamps[-1])
            self.assertEqual(len(second.measurements), 4)
            self.assertEqual(second.labels['timestamp'].tolist(), list(timestamps[2:6]))
            self.assertEqual(len(dt.labeled_measurements), 5)
            self.assertFalse(dt.has_pending_data(timestamps[-1]))
            with self.assertRaises(ValueError):
                dt.sync(timestamps[0])


class EventQueueTest(unittest.TestCase):

    def test_order_by_time_priority_and_insertion(self):
        queue = EventQueue()
        time = pd.Timestamp('2020-01-01')
        queue.push(Event(time + pd.Timedelta(hours=1), 0, 'LATER'))
        queue.push(Event(time, 2, 'INACTIVE'))
        queue.push(Event(time, 1, 'SYNC'))
        queue.push(Event(time, 0, 'ACTIVE-A'))
        queue.push(Event(time, 0, 'ACTIVE-B'))
        order = [queue.pop().event_type for _ in range(len(queue))]
        self.assertEqual(order, ['ACTIVE-A', 'ACTIVE-B', 'SYNC', 'INACTIVE', 'LATER'])


if __name__ == '__main__':
    unittest.main()
