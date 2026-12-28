import type { SolarConfig, SolarPosition, Vec3Tuple } from '../types.js';
import { clamp, DEG_TO_RAD, RAD_TO_DEG } from '../math/linalg.js';

/**
 * Default solar coordinates: Israel (Tel Aviv / Central Israel, 32.0853° N, 34.7818° E),
 * plus standard Israeli reference cities for architectural sun & shadow studies.
 */
export const ISRAEL_DEFAULT_LATITUDE = 32.0853;
export const ISRAEL_DEFAULT_LONGITUDE = 34.7818;

export const ISRAEL_SOLAR_LOCATIONS = {
  telAviv: { latitude: 32.0853, longitude: 34.7818, defaultTzWinter: 2, defaultTzSummer: 3 },
  jerusalem: { latitude: 31.7683, longitude: 35.2137, defaultTzWinter: 2, defaultTzSummer: 3 },
  haifa: { latitude: 32.794, longitude: 34.9896, defaultTzWinter: 2, defaultTzSummer: 3 },
  beerSheva: { latitude: 31.253, longitude: 34.7915, defaultTzWinter: 2, defaultTzSummer: 3 },
} as const;

export function createDefaultSolarConfig(overrides?: Partial<SolarConfig>): SolarConfig {
  return {
    enabled: true,
    shadowsEnabled: true,
    latitude: ISRAEL_DEFAULT_LATITUDE,
    longitude: ISRAEL_DEFAULT_LONGITUDE,
    year: 2026,
    month: 6,
    day: 21,
    hour: 10.5,
    timezoneOffsetHours: 3, // Israel Daylight Time (UTC+3) in June
    shadowMapSize: 2048,
    ambientIntensity: 0.35,
    sunIntensity: 0.95,
    ...overrides,
  };
}

/**
 * Computes Julian Day from Gregorian calendar date and UTC fractional hour.
 */
export function computeJulianDay(
  year: number,
  month: number,
  day: number,
  utcHour: number
): number {
  let y = year;
  let m = month;
  if (m <= 2) {
    y -= 1;
    m += 12;
  }
  const A = Math.floor(y / 100);
  const B = 2 - A + Math.floor(A / 4);
  const dayFraction = (day + utcHour / 24.0);
  return (
    Math.floor(365.25 * (y + 4716)) +
    Math.floor(30.6001 * (m + 1)) +
    dayFraction +
    B -
    1524.5
  );
}

/**
 * NOAA Astronomical Solar Position Calculator.
 * Computes high-precision solar altitude, azimuth (clockwise from true North),
 * declination, equation of time, and Z-up 3D directional light vector (`X=East, Y=North, Z=Up`).
 */
export function computeSolarPosition(input: {
  latitude?: number;
  longitude?: number;
  year: number;
  month: number;
  day: number;
  hour: number;
  timezoneOffsetHours?: number;
}): SolarPosition {
  const latDeg = clamp(input.latitude ?? ISRAEL_DEFAULT_LATITUDE, -89.99, 89.99);
  const lonDeg = clamp(input.longitude ?? ISRAEL_DEFAULT_LONGITUDE, -180, 180);
  const tz = input.timezoneOffsetHours ?? 2;
  const utcHour = input.hour - tz;

  const jd = computeJulianDay(input.year, input.month, input.day, utcHour);
  const T = (jd - 2451545.0) / 36525.0;

  // Geometric mean longitude of the sun (deg)
  let L0 = (280.46646 + T * (36000.76983 + T * 0.0003032)) % 360;
  if (L0 < 0) L0 += 360;

  // Geometric mean anomaly of the sun (deg)
  const M = 357.52911 + T * (35999.05029 - 0.0001537 * T);
  const Mrad = M * DEG_TO_RAD;

  // Eccentricity of Earth's orbit
  const e = 0.016708634 - T * (0.000042037 + 0.0000001267 * T);

  // Sun equation of center (deg)
  const C =
    Math.sin(Mrad) * (1.914602 - T * (0.004817 + 0.000014 * T)) +
    Math.sin(2 * Mrad) * (0.019993 - 0.000101 * T) +
    Math.sin(3 * Mrad) * 0.000289;

  const sunTrueLong = L0 + C;
  const omega = 125.04 - 1934.136 * T;
  const omegaRad = omega * DEG_TO_RAD;
  const lambda = sunTrueLong - 0.00569 - 0.00478 * Math.sin(omegaRad);
  const lambdaRad = lambda * DEG_TO_RAD;

  // Mean and corrected obliquity of the ecliptic (deg)
  const seconds = 21.448 - T * (46.815 + T * (0.00059 - T * 0.001813));
  const eps0 = 23.0 + (26.0 + seconds / 60.0) / 60.0;
  const eps = eps0 + 0.00256 * Math.cos(omegaRad);
  const epsRad = eps * DEG_TO_RAD;

  // Solar declination
  const sinDecl = clamp(Math.sin(epsRad) * Math.sin(lambdaRad), -1, 1);
  const declRad = Math.asin(sinDecl);
  const declinationDeg = declRad * RAD_TO_DEG;

  // Equation of time (minutes)
  const y = Math.pow(Math.tan(epsRad * 0.5), 2);
  const L0rad = L0 * DEG_TO_RAD;
  const eqTimeMin =
    4.0 *
    RAD_TO_DEG *
    (y * Math.sin(2 * L0rad) -
      2.0 * e * Math.sin(Mrad) +
      4.0 * e * y * Math.sin(Mrad) * Math.cos(2 * L0rad) -
      0.5 * y * y * Math.sin(4 * L0rad) -
      1.25 * e * e * Math.sin(2 * Mrad));

  // True solar time (minutes in [0, 1440))
  const timeOffsetMin = eqTimeMin + 4.0 * lonDeg - 60.0 * tz;
  const trueSolarTimeMin = (((input.hour * 60.0 + timeOffsetMin) % 1440.0) + 1440.0) % 1440.0;

  // Hour angle (degrees, negative in morning, 0 at solar noon, positive in afternoon)
  const hourAngleDeg = trueSolarTimeMin / 4.0 - 180.0;
  const haRad = hourAngleDeg * DEG_TO_RAD;
  const latRad = latDeg * DEG_TO_RAD;

  const cosZenith = clamp(
    Math.sin(latRad) * Math.sin(declRad) +
      Math.cos(latRad) * Math.cos(declRad) * Math.cos(haRad),
    -1,
    1
  );
  const rawZenithDeg = Math.acos(cosZenith) * RAD_TO_DEG;
  const exoatmElevationDeg = 90.0 - rawZenithDeg;

  // NOAA atmospheric refraction correction (degrees)
  let refractionDeg = 0;
  if (exoatmElevationDeg > 85.0) {
    refractionDeg = 0;
  } else {
    const te = Math.tan(exoatmElevationDeg * DEG_TO_RAD);
    if (exoatmElevationDeg > 5.0) {
      refractionDeg =
        (58.1 / te - 0.07 / (te * te * te) + 0.000086 / Math.pow(te, 5)) / 3600.0;
    } else if (exoatmElevationDeg > -0.575) {
      refractionDeg =
        (1735.0 +
          exoatmElevationDeg *
            (-518.2 +
              exoatmElevationDeg *
                (103.4 + exoatmElevationDeg * (-12.79 + exoatmElevationDeg * 0.711)))) /
        3600.0;
    } else {
      refractionDeg = (-20.774 / te) / 3600.0;
    }
  }

  const zenithDeg = rawZenithDeg - refractionDeg;
  const altitudeDeg = 90.0 - zenithDeg;

  // Stable azimuth clockwise from North (0=N, 90=E, 180=S, 270=W)
  const azEast = -Math.sin(haRad) * Math.cos(declRad);
  const azNorth =
    Math.sin(declRad) * Math.cos(latRad) -
    Math.cos(declRad) * Math.sin(latRad) * Math.cos(haRad);
  let azimuthDeg = Math.atan2(azEast, azNorth) * RAD_TO_DEG;
  if (azimuthDeg < 0) azimuthDeg += 360.0;

  const altRad = altitudeDeg * DEG_TO_RAD;
  const azRad = azimuthDeg * DEG_TO_RAD;
  const cosAlt = Math.cos(altRad);
  const directionToSun: Vec3Tuple = [
    cosAlt * Math.sin(azRad), // +X = East
    cosAlt * Math.cos(azRad), // +Y = North
    Math.sin(altRad),         // +Z = Up
  ];

  return {
    altitudeDeg,
    azimuthDeg,
    zenithDeg,
    declinationDeg,
    equationOfTimeMin: eqTimeMin,
    directionToSun,
    isAboveHorizon: altitudeDeg > 0,
  };
}
