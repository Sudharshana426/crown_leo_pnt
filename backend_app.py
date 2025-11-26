from __future__ import annotations

import math
import time
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import requests
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pyproj import Transformer
from skyfield.api import EarthSatellite, load, wgs84
from skyfield.framelib import itrs

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TLE_SOURCES: Dict[str, str] = {
    "starlink": "https://celestrak.org/NORAD/elements/gp.php?GROUP=STARLINK&FORMAT=tle",
    "oneweb": "https://celestrak.org/NORAD/elements/gp.php?GROUP=ONEWEB&FORMAT=tle",
    "orbcomm": "https://celestrak.org/NORAD/elements/gp.php?GROUP=ORBCOMM&FORMAT=tle",
    "earth_obs": "https://celestrak.org/NORAD/elements/gp.php?GROUP=earth_observation&FORMAT=tle",
    "iridium": "https://celestrak.org/NORAD/elements/gp.php?GROUP=IRIDIUM&FORMAT=tle",
    "iridium-next": "https://celestrak.org/NORAD/elements/gp.php?GROUP=IRIDIUM-NEXT&FORMAT=tle",
    "globalstar": "https://celestrak.org/NORAD/elements/gp.php?GROUP=GLOBALSTAR&FORMAT=tle",
}

#OBSERVER_LAT = 12.970757101521212
#OBSERVER_LON = 80.0435553504264
#OBSERVER_ALT = 0.0
OBSERVER_LAT = 18.49259
OBSERVER_LON = 74.025483
OBSERVER_ALT = 0.0
CACHE_TTL_SECONDS = 1800  # 30 minutes
MAX_SATELLITES_PER_REQUEST = 100
EARTH_RADIUS_M = 6_378_137.0

# ---------------------------------------------------------------------------
# Skyfield / Projection objects
# ---------------------------------------------------------------------------

ts = load.timescale()
ECEF_TO_LLA = Transformer.from_crs(4978, 4979, always_xy=True)
observer_topos = wgs84.latlon(OBSERVER_LAT, OBSERVER_LON, elevation_m=OBSERVER_ALT)


class CachedConstellation:
    def __init__(self, constellation: str, entries: List[Dict[str, object]]):
        self.constellation = constellation
        self.entries = entries
        self.timestamp = time.time()

    def expired(self) -> bool:
        return (time.time() - self.timestamp) > CACHE_TTL_SECONDS


tle_cache: Dict[str, CachedConstellation] = {}


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def fetch_tle_text(url: str) -> str:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.text


def load_constellation(constellation: str) -> CachedConstellation:
    if constellation not in TLE_SOURCES:
        raise HTTPException(status_code=404, detail=f"Unknown constellation '{constellation}'")

    cached = tle_cache.get(constellation)
    if cached and not cached.expired():
        return cached

    tle_text = fetch_tle_text(TLE_SOURCES[constellation])
    lines = tle_text.strip().splitlines()
    entries: List[Dict[str, object]] = []

    for i in range(0, len(lines), 3):
        try:
            name = lines[i].strip()
            line1 = lines[i + 1].strip()
            line2 = lines[i + 2].strip()
        except IndexError:
            continue
        satellite = EarthSatellite(line1, line2, name, ts)
        entries.append({"name": name, "line1": line1, "line2": line2, "sat": satellite, "constellation": constellation})

    cached = CachedConstellation(constellation, entries)
    tle_cache[constellation] = cached
    return cached


def propagate_state(entry: Dict[str, object]):
    sat: EarthSatellite = entry["sat"]  # type: ignore[assignment]
    now = datetime.now(timezone.utc)
    t = ts.from_datetime(now)

    difference = sat - observer_topos
    topocentric = difference.at(t)
    alt, az, distance = topocentric.altaz()
    if alt.degrees <= 0:
        return None

    geocentric = sat.at(t)
    ecef_xyz = geocentric.frame_xyz(itrs)
    x_m, y_m, z_m = ecef_xyz.m
    lat_deg, lon_deg, alt_m = ECEF_TO_LLA.transform(x_m, y_m, z_m)

    pos_km = geocentric.position.km
    vel_km_s = geocentric.velocity.km_per_s

    model = sat.model
    semi_major_axis_m = getattr(model, "a", 0.0) * EARTH_RADIUS_M
    eccentricity = getattr(model, "ecco", 0.0)
    inclination_deg = math.degrees(getattr(model, "inclo", 0.0))
    raan_deg = math.degrees(getattr(model, "nodeo", 0.0))
    arg_perigee_deg = math.degrees(getattr(model, "argpo", 0.0))
    mean_anomaly_deg = math.degrees(getattr(model, "mo", 0.0))
    mean_motion_rev_per_day = (
        getattr(model, "no_kozai", 0.0) * 60.0 * 24.0 / (2 * math.pi)
    )

    epoch = sat.epoch.utc_datetime().replace(tzinfo=timezone.utc)
    tle_age_days = (now - epoch).total_seconds() / 86400.0

    altitude_km = alt_m / 1_000.0
    footprint_km = calc_footprint_km(alt_m)

    return {
        "satelliteId": getattr(model, "satnum", entry["name"]),
        "name": entry["name"],
        "timestamp": now.isoformat(),
        "tleAgeDays": tle_age_days,
        "constellation": entry.get("constellation"),
        "tle": {"line1": entry["line1"], "line2": entry["line2"]},
        "geodetic": {"lat": lat_deg, "lon": lon_deg, "alt_m": alt_m},
        "eci": {
            "position_m": {
                "x": pos_km[0] * 1_000,
                "y": pos_km[1] * 1_000,
                "z": pos_km[2] * 1_000,
            },
            "velocity_m_s": {
                "x": vel_km_s[0] * 1_000,
                "y": vel_km_s[1] * 1_000,
                "z": vel_km_s[2] * 1_000,
            },
        },
        "keplerian": {
            "semiMajorAxis_m": semi_major_axis_m,
            "eccentricity": eccentricity,
            "inclination_deg": inclination_deg,
            "raan_deg": raan_deg,
            "argPerigee_deg": arg_perigee_deg,
            "meanAnomaly_deg": mean_anomaly_deg,
            "meanMotion_rev_per_day": mean_motion_rev_per_day,
        },
        "cartesianJ2000_m": {"x": pos_km[0] * 1_000, "y": pos_km[1] * 1_000, "z": pos_km[2] * 1_000},
        "lookAngles": {
            "azimuth_deg": az.degrees,
            "elevation_deg": alt.degrees,
            "range_km": distance.km,
        },
        "footprint_km": footprint_km,
        "altitude_km": altitude_km,
    }


def calc_footprint_km(alt_m: float) -> float:
    if alt_m <= 0:
        return 0.0
    central_angle = math.acos(EARTH_RADIUS_M / (EARTH_RADIUS_M + alt_m))
    return (EARTH_RADIUS_M * central_angle) / 1_000.0


def compute_pass_predictions(
    sat: EarthSatellite,
    hours_ahead: int = 24,
    step_seconds: int = 60,
    min_elevation: float = 10.0,
):
    start = datetime.now(timezone.utc)
    end = start + timedelta(hours=hours_ahead)
    passes: List[Dict[str, object]] = []
    current_pass: Optional[Dict[str, object]] = None

    current_time = start
    while current_time <= end:
        t = ts.from_datetime(current_time)
        difference = sat - observer_topos
        topocentric = difference.at(t)
        alt, az, distance = topocentric.altaz()
        elevation = alt.degrees

        if elevation >= min_elevation:
            if current_pass is None:
                current_pass = {
                    "riseTime": current_time.isoformat(),
                    "riseAzimuth_deg": az.degrees,
                    "maxElevation_deg": elevation,
                    "maxElevationTime": current_time.isoformat(),
                    "rangeAtMax_km": distance.km,
                }
            else:
                if elevation > current_pass["maxElevation_deg"]:
                    current_pass["maxElevation_deg"] = elevation
                    current_pass["maxElevationTime"] = current_time.isoformat()
                    current_pass["rangeAtMax_km"] = distance.km
        elif current_pass is not None:
            current_pass["setTime"] = current_time.isoformat()
            current_pass["setAzimuth_deg"] = az.degrees
            duration = (
                datetime.fromisoformat(current_pass["setTime"])  # type: ignore[arg-type]
                - datetime.fromisoformat(current_pass["riseTime"])  # type: ignore[arg-type]
            ).total_seconds()
            current_pass["duration_seconds"] = duration
            passes.append(current_pass)
            current_pass = None

        current_time += timedelta(seconds=step_seconds)

    return passes


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(title="LEO PNT Backend", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "timestamp": datetime.now(timezone.utc).isoformat()}


@app.get("/constellations")
def list_constellations():
    """List all available satellite constellations."""
    return {
        "constellations": [
            {"id": k, "name": k.replace("_", " ").title()} for k in TLE_SOURCES.keys()
        ]
    }


@app.get("/satellites")
def get_visible_satellites(
    constellation: str = Query("iridium"),
    limit: int = Query(20, ge=1, le=MAX_SATELLITES_PER_REQUEST),
):
    cache = load_constellation(constellation.lower())
    payload: List[Dict[str, object]] = []
    for entry in cache.entries:
        entry["constellation"] = constellation  # annotate for payload
        state = propagate_state(entry)
        if state:
            payload.append(state)
        if len(payload) >= limit:
            break
    return {"count": len(payload), "constellation": constellation, "items": payload}


@app.get("/satellites/{satellite_id}/passes")
def passes(
    satellite_id: str,
    constellation: str = Query("starlink"),
    hours: int = Query(12, ge=1, le=48),
    min_elevation: float = Query(10.0, ge=0.0, le=45.0),
):
    cache = load_constellation(constellation.lower())
    target = None
    for entry in cache.entries:
        sat: EarthSatellite = entry["sat"]  # type: ignore[assignment]
        if str(getattr(sat.model, "satnum", entry["name"])) == satellite_id:
            target = sat
            break
    if target is None:
        raise HTTPException(status_code=404, detail="Satellite not found in requested constellation")
    passes = compute_pass_predictions(target, hours_ahead=hours, min_elevation=min_elevation)
    return {"satelliteId": satellite_id, "constellation": constellation, "passes": passes}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend_app:app", host="0.0.0.0", port=8001, reload=True)

