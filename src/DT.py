from dataclasses import dataclass

import pandas as pd

from dataset import load_patient_data


@dataclass(frozen=True)
class DTUpdate:
    """Data received by a DT at one synchronisation with its patient."""
    dt_id: str
    time: pd.Timestamp
    # Measurements acquired since the previous synchronisation
    measurements: pd.DataFrame
    # Rows whose label became observable since the previous synchronisation
    labels: pd.DataFrame

    @property
    def is_empty(self) -> bool:
        return self.measurements.empty and self.labels.empty


class DT:
    """
    Digital Twin of a patient. It replays the patient's measurements over
    time: at each synchronisation (sync) it receives the measurements acquired
    up to the current simulation time, and the labels that have become
    observable by then. It never sees data from the future.
    """

    def __init__(self, dt_id: str, data_path: str, label_column: str, label_horizon_steps: int):
        self._dt_id = dt_id
        self._label_column = label_column
        self._label_horizon_steps = label_horizon_steps
        self._data = load_patient_data(data_path, label_column, label_horizon_steps)
        self._has_label = self._data[label_column].notna().to_numpy()
        self._is_active = False
        self._activated_at = None
        self._deactivated_at = None
        self._dt_aggregate = None
        # Synchronisation state: time of the last sync and number of rows received
        self._last_sync_time = None
        self._acquired_rows = 0

    @property
    def dt_id(self) -> str:
        return self._dt_id

    @property
    def label_column(self) -> str:
        return self._label_column

    def activate(self, current_time: pd.Timestamp) -> None:
        self._is_active = True
        self._activated_at = current_time

    def deactivate(self, current_time: pd.Timestamp) -> None:
        self._is_active = False
        self._deactivated_at = current_time

    @property
    def is_active(self) -> bool:
        return self._is_active

    @property
    def activated_at(self) -> pd.Timestamp | None:
        return self._activated_at

    @property
    def deactivated_at(self) -> pd.Timestamp | None:
        return self._deactivated_at

    @property
    def dt_aggregate(self):
        return self._dt_aggregate

    @dt_aggregate.setter
    def dt_aggregate(self, dta) -> None:
        self._dt_aggregate = dta

    @property
    def last_sync_time(self) -> pd.Timestamp | None:
        return self._last_sync_time

    def _labeled_rows(self, acquired_rows: int) -> int:
        # The label of row i is observable once row i + horizon has been acquired
        return max(0, acquired_rows - self._label_horizon_steps)

    def _rows_with_label(self, start: int, end: int) -> pd.DataFrame:
        rows = self._data.iloc[start:end]
        has_label = self._has_label[start:end]
        return rows if has_label.all() else rows[has_label]

    def has_pending_data(self, current_time: pd.Timestamp) -> bool:
        """True if some measurement up to current_time has not been received yet."""
        return self._data['timestamp'].searchsorted(current_time, side='right') > self._acquired_rows

    def sync(self, current_time: pd.Timestamp) -> DTUpdate:
        """Receives the measurements acquired in (last sync, current_time]."""
        if self._last_sync_time is not None and current_time < self._last_sync_time:
            raise ValueError(
                f'DT {self._dt_id}: cannot synchronise at {current_time}, '
                f'already synchronised at {self._last_sync_time}'
            )
        acquired_rows = int(self._data['timestamp'].searchsorted(current_time, side='right'))
        new_measurements = self._data.iloc[self._acquired_rows:acquired_rows]
        new_labels = self._rows_with_label(
            self._labeled_rows(self._acquired_rows), self._labeled_rows(acquired_rows),
        )
        self._acquired_rows = acquired_rows
        self._last_sync_time = current_time
        return DTUpdate(
            dt_id=self._dt_id,
            time=current_time,
            measurements=new_measurements,
            labels=new_labels,
        )

    @property
    def measurements(self) -> pd.DataFrame:
        """Every measurement received so far."""
        return self._data.iloc[:self._acquired_rows]

    @property
    def labeled_measurements(self) -> pd.DataFrame:
        """Measurements received so far whose label is already observable."""
        return self._rows_with_label(0, self._labeled_rows(self._acquired_rows))

    @property
    def measurement_count(self) -> int:
        return self._acquired_rows

    @property
    def total_measurement_count(self) -> int:
        """Measurements of the whole patient history (received or not)."""
        return len(self._data)

    def __repr__(self) -> str:
        return f'DT({self._dt_id})'
