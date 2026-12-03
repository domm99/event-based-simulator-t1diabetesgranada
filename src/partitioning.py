"""
Assignment of the patients (DTs) to the hospitals (DTAs).
"""
import random
from pathlib import Path

import pandas as pd

def balanced_split(xs, n):
    if n <= 0:
        raise ValueError("n must be greater than zero")
    if n > len(xs):
        raise ValueError("n must not be greater than xs length")

    k, r = divmod(len(xs), n)

    return [
        xs[i * k + min(i, r) : (i + 1) * k + min(i + 1, r)]
        for i in range(n)
    ]

def count_patient_labels(
    patient_id: str,
    data_dir: Path,
    label_col: str = "target_any_within_t",
) -> dict[str, int]:
    csv_path = data_dir / f"{patient_id}.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found for patient {patient_id}: {csv_path}")

    columns = list(pd.read_csv(csv_path, nrows=0).columns)

    if label_col not in columns:
        raise ValueError(
            f"Column '{label_col}' not found in {csv_path}. "
            f"Available columns: {columns}"
        )

    df = pd.read_csv(csv_path, usecols=[label_col])

    labels = df[label_col].astype(str).str.strip().str.lower()
    counts = labels.value_counts().to_dict()

    return {
        "normal": counts.get("normal", 0),
        "hyper": counts.get("hyper", 0),
        "hypo": counts.get("hypo", 0),
        "total": len(labels),
    }

def get_patient_score(
    counts: dict[str, int],
    target_label: str,
) -> float:
    total = counts["total"]

    if total <= 0:
        return 0.0

    if target_label == "normal":
        return counts["normal"] / total

    if target_label == "hyper":
        return counts["hyper"] / total

    if target_label == "hypo":
        return counts["hypo"] / total

    if target_label == "event":
        return (counts["hyper"] + counts["hypo"]) / total

    raise ValueError(
        "target_label must be one of: "
        "'normal', 'hyper', 'hypo', 'event'"
    )

def split_patients_label_skew(
    all_patients,
    config,
    data_dir: str | Path,
    label_col: str = "target_any_within_t",
    target_label: str = "event",
    ascending: bool = True,
    shuffle_ties: bool = True,
) -> dict[str, list[str]]:
    """
    Patient-level label-skew split.

    all_patients only needs to contain:
        {"patient_id": "LIB193263"}

    The function reads each patient CSV, computes the target label ratio,
    sorts patients by that ratio, and assigns consecutive blocks to hospitals.

    target_label:
        "event"  -> hyper + hypo ratio
        "hyper"  -> hyper ratio
        "hypo"   -> hypo ratio
        "normal" -> normal ratio
    """

    data_dir = Path(data_dir)

    patient_scores = []

    for patient in all_patients:
        patient_id = patient["patient_id"]

        counts = count_patient_labels(
            patient_id=patient_id,
            data_dir=data_dir,
            label_col=label_col,
        )

        score = get_patient_score(
            counts=counts,
            target_label=target_label,
        )

        patient_scores.append({
            "patient_id": patient_id,
            "score": score,
            "counts": counts,
        })

    if shuffle_ties:
        random.shuffle(patient_scores)

    patient_scores = sorted(
        patient_scores,
        key=lambda x: x["score"],
        reverse=not ascending,
    )

    patient_ids = [p["patient_id"] for p in patient_scores]

    split = balanced_split(patient_ids, config.number_of_hospitals)

    return {
        f"Hospital-{h}": patients
        for h, patients in enumerate(split)
    }

def split_patients(all_patients, config) -> dict[str, list[str]]:
    ids = [p['patient_id'] for p in all_patients]
    random.shuffle(ids)
    split = balanced_split(ids, config.number_of_hospitals)
    return {
        f'Hospital-{h}': patients
        for h, patients in enumerate(split)
    }

def cap_patients_for_hospitals(
    mapping_dtas_dts: dict[str, list[str]],
    hospital_patient_caps: dict[str, int],
) -> dict[str, list[str]]:
    if not hospital_patient_caps:
        return mapping_dtas_dts

    capped_hospitals = set(hospital_patient_caps)
    receiver_hospitals = [
        hospital_id for hospital_id in mapping_dtas_dts
        if hospital_id not in capped_hospitals
    ]
    if not receiver_hospitals:
        raise ValueError(
            'At least one uncapped hospital is required to receive extra patients'
        )

    updated_mapping = {
        hospital_id: list(patient_ids)
        for hospital_id, patient_ids in mapping_dtas_dts.items()
    }
    extra_patients: list[str] = []

    for hospital_id, patient_cap in hospital_patient_caps.items():
        if hospital_id not in updated_mapping:
            raise ValueError(f'Unknown hospital id: {hospital_id}')
        if patient_cap < 0:
            raise ValueError(f'Patient cap must be non-negative for {hospital_id}')

        # Keep a random subset of the hospital patients: with the label-skew
        # split the list is sorted by event ratio, so truncating it would keep
        # only the patients with the fewest events.
        patients = list(updated_mapping[hospital_id])
        random.shuffle(patients)
        updated_mapping[hospital_id] = patients[:patient_cap]
        extra_patients.extend(patients[patient_cap:])

    for index, patient_id in enumerate(extra_patients):
        receiver_id = receiver_hospitals[index % len(receiver_hospitals)]
        updated_mapping[receiver_id].append(patient_id)

    return updated_mapping
