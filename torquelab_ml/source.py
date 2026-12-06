"""Read-only source ingestion, validation, and deterministic SI preprocessing."""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pandas as pd

from .config import BOUNDS, DATABASE, LBFT_TO_NM, LB_TO_KG, TARGET, VALID_DRIVETRAINS


class DataIngestionError(RuntimeError):
    """Source database could not be read or does not match its expected schema."""


def _number(value: object) -> float | None:
    if value is None:
        return None
    match = re.search(r"-?\d+(?:\.\d+)?", str(value).replace(",", ""))
    return float(match.group()) if match else None

def _torque_lb_ft(value: object) -> float | None:
    """Accept numeric lb-ft spellings only; reject unknown or mixed units."""
    if value is None:
        return None
    raw = str(value).strip().lower().replace("−", "-")
    if not re.search(r"\blb\s*[- ]?\s*ft\b", raw):
        return None
    return _number(raw)

def _family_key(manufacturer: str, model: str) -> str:
    """Group nameplate variants so related trims cannot cross the split.

    Most models use their first normalized token as the nameplate. Known
    multi-token nameplates retain the second token, including Tesla Model
    variants, BMW numbered Series, Mercedes classes and common SUV names.
    """
    tokens = re.findall(r"[a-z0-9]+", str(model).lower())
    if not tokens:
        return f"{manufacturer.lower()}::unknown"
    make = manufacturer.strip().lower()
    joined = " ".join(tokens[:2])
    base = tokens[0]
    if make == "bmw":
        # 320i / 330e / M340i are trims within the corresponding numbered
        # Series. M3 and M4 remain their own nameplates.
        bmw_series = re.fullmatch(r"m?([1-8])\d{2}(?:i|d|e|x)?", tokens[0])
        if bmw_series:
            base = f"{bmw_series.group(1)} series"
    two_word_prefixes = {
        "model", "3 series", "5 series", "6 series", "7 series", "8 series",
        "1 series", "2 series", "c class", "e class", "s class", "a class",
        "g class", "range rover", "land cruiser", "grand cherokee", "f series",
    }
    if joined in two_word_prefixes:
        base = joined
    elif make == "mercedes-benz" and tokens[0] in {"a", "b", "c", "e", "s", "g"}:
        base = f"{tokens[0]} class"
    elif make == "tesla" and tokens[0] in {"model", "s", "3", "x", "y"}:
        base = f"model {tokens[1]}" if tokens[0] == "model" and len(tokens) > 1 else f"model {tokens[0]}"
    return f"{make}::{base}"

def prepare_dataset(database: Path = DATABASE) -> tuple[pd.DataFrame, dict[str, object]]:
    """Select source-verified gasoline rows, validate, and engineer SI features."""
    try:
        with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
            connection.row_factory = sqlite3.Row
            raw = pd.DataFrame([dict(row) for row in connection.execute("SELECT * FROM cars")])
    except sqlite3.Error as exc:
        raise DataIngestionError(f"Could not read source database at {database}: {exc}") from exc

    required_columns = {
        "sources", "propulsion", "power_hp", "torque", "curb_weight_lb",
        "drivetrain", "0_60_mph_sec", "car_id", "manufacturer", "model",
    }
    missing_columns = required_columns.difference(raw.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise DataIngestionError(f"Source database cars table is missing required columns: {missing}")

    total = len(raw)
    exact_source = raw["sources"].fillna("").str.strip().eq("Car & Driver")
    gasoline = raw["propulsion"].fillna("").str.strip().str.casefold().eq("petrol")
    source_pool = raw.loc[exact_source & gasoline].copy()
    missing = {
        "horsepower": source_pool["power_hp"].isna(),
        "torque": source_pool["torque"].map(_torque_lb_ft).isna(),
        "curb weight": source_pool["curb_weight_lb"].isna(),
        "drivetrain": source_pool["drivetrain"].fillna("").str.strip().eq(""),
        "genuine 0-60 target": source_pool["0_60_mph_sec"].isna(),
    }

    rows = []
    exclusion_counts = {
        "not_exact_car_and_driver_source_or_not_gasoline": total - len(source_pool),
        "incomplete_required_fields": 0,
        "implausible_or_malformed_values": 0,
        "duplicate_records": 0,
    }
    seen_ids = set()
    for _, row in source_pool.iterrows():
        car_id = str(row.get("car_id") or "")
        if car_id in seen_ids:
            exclusion_counts["duplicate_records"] += 1
            continue
        seen_ids.add(car_id)

        torque = _torque_lb_ft(row.get("torque"))
        hp = _number(row.get("power_hp"))
        weight_lb = _number(row.get("curb_weight_lb"))
        target = _number(row.get("0_60_mph_sec"))
        drivetrain = str(row.get("drivetrain") or "").strip().upper()
        if hp is None or torque is None or weight_lb is None or target is None or not drivetrain:
            exclusion_counts["incomplete_required_fields"] += 1
            continue
        valid = (
            BOUNDS["power_hp"][0] <= hp <= BOUNDS["power_hp"][1]
            and BOUNDS["torque_lb_ft"][0] < torque <= BOUNDS["torque_lb_ft"][1]
            and BOUNDS["curb_weight_lb"][0] <= weight_lb <= BOUNDS["curb_weight_lb"][1]
            and BOUNDS["zero_to_sixty_s"][0] <= target <= BOUNDS["zero_to_sixty_s"][1]
            and drivetrain in VALID_DRIVETRAINS
        )
        if not valid:
            exclusion_counts["implausible_or_malformed_values"] += 1
            continue

        weight_kg = weight_lb * LB_TO_KG
        torque_nm = torque * LBFT_TO_NM
        model = str(row["model"]).strip()
        manufacturer = str(row["manufacturer"]).strip()
        year = str(row.get("year") or "").strip()
        rows.append({
            "car_id": car_id,
            "manufacturer": manufacturer,
            "model": model,
            # Dataset A has a model string, not a separate trim field. Retain
            # that exact source label as trim; do not infer a trim designation.
            "trim": model,
            "year": year,
            "engine": str(row.get("engine") or "").strip(),
            "power_hp": hp,
            "torque_nm": torque_nm,
            "weight_kg": weight_kg,
            "drivetrain": drivetrain,
            TARGET: target,
            "power_hp_per_1000kg": hp / (weight_kg / 1000.0),
            "torque_nm_per_1000kg": torque_nm / (weight_kg / 1000.0),
            "group_key": _family_key(manufacturer, model),
            "source": "Car & Driver",
            "source_target_field": "zero_to_60_mph",
        })

    prepared = pd.DataFrame(rows)
    exclusions = {
        **exclusion_counts,
        "total_source_rows": total,
        "exact_source_gasoline_pool": len(source_pool),
        "clean_rows": len(prepared),
        "unique_nameplate_groups": int(prepared["group_key"].nunique()) if len(prepared) else 0,
        "missing_by_required_field_in_source_pool": {key: int(mask.sum()) for key, mask in missing.items()},
        "bounds": BOUNDS,
        "unit_conversions": {
            "curb weight": "lb × 0.45359237 = kg",
            "torque": "lb-ft × 1.3558179483 = N·m",
            "power": "horsepower (hp), retained as published",
        },
        "source_rule": "propulsion exactly Petrol AND source list exactly Car & Driver",
        "target_rule": "0_60_mph_sec sourced from Car & Driver parser's dedicated zero_to_60_mph field; never 0-62 mph or 0-100 km/h",
        "trim_rule": "trim is a copy of the source model label; no inferred trim parsing",
        "group_rule": "manufacturer plus normalized nameplate family prefix; grouped split keeps each family in one partition",
    }
    return prepared, exclusions
