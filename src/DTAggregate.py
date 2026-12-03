import pandas as pd

from DT import DT


class DTAggregate:
    """
    Digital Twin Aggregate of an institution (hospital). It groups the DTs of
    the institution's patients: the active ones (currently monitored) and
    every DT ever registered, whose data still belongs to the local data set
    of the institution when retain_inactive_patient_data is True.
    """

    def __init__(self, dta_id: str, retain_inactive_patient_data: bool = True):
        self._dta_id = dta_id
        self._retain_inactive_patient_data = retain_inactive_patient_data
        self._active_dts: dict[str, DT] = {}
        self._registered_dts: dict[str, DT] = {}

    @property
    def dta_id(self) -> str:
        return self._dta_id

    def register_active_dt(self, dt: DT) -> None:
        self._active_dts[dt.dt_id] = dt
        self._registered_dts[dt.dt_id] = dt
        dt.dt_aggregate = self

    def unregister_active_dt(self, dt_id: str) -> None:
        self._active_dts.pop(dt_id, None)

    @property
    def active_dts(self) -> list[DT]:
        return list(self._active_dts.values())

    @property
    def registered_dts(self) -> list[DT]:
        return list(self._registered_dts.values())

    @property
    def data_source_dts(self) -> list[DT]:
        """DTs whose data form the local data set of the institution."""
        if self._retain_inactive_patient_data:
            return self.registered_dts
        return self.active_dts

    def _collect(self, frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
        frames = {dt_id: frame for dt_id, frame in frames.items() if not frame.empty}
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, names=['dt_id', 'row']).reset_index(level='dt_id').reset_index(drop=True)

    def measurements(self) -> pd.DataFrame:
        """Local data set: measurements received so far by the DTs (with a dt_id column)."""
        return self._collect({dt.dt_id: dt.measurements for dt in self.data_source_dts})

    def labeled_measurements(self) -> pd.DataFrame:
        """Local data set restricted to the rows whose label is already observable."""
        return self._collect({dt.dt_id: dt.labeled_measurements for dt in self.data_source_dts})

    @property
    def measurement_count(self) -> int:
        return sum(dt.measurement_count for dt in self.data_source_dts)

    def __repr__(self) -> str:
        return f'DTAggregate({self._dta_id}, active={len(self._active_dts)}, registered={len(self._registered_dts)})'
