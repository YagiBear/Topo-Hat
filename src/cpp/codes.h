// Names and meanings for ITM error codes, warning bits and propagation modes.
// Header-only; no Python dependency.
#pragma once

#include <cstddef>

namespace topohat {

struct CodeInfo {
  int code;
  const char *name;
  const char *meaning;
};

constexpr int kErrTerrainMissing = 2000;
constexpr int kErrPathTooShort = 2001;
constexpr int kErrNonFiniteElevation = 2002;
constexpr int kErrProfileTooShort = 2003;
constexpr int kErrNonFiniteResult = 2004;
constexpr int kErrInvalidZone = 2005;
constexpr int kErrInvalidClutterHeight = 2006;

inline constexpr CodeInfo kErrors[] = {
    {1000, "ERROR__TX_TERMINAL_HEIGHT", "TX terminal height is out of range"},
    {1001, "ERROR__RX_TERMINAL_HEIGHT", "RX terminal height is out of range"},
    {1002, "ERROR__INVALID_RADIO_CLIMATE", "Invalid value for radio climate"},
    {1003, "ERROR__INVALID_TIME", "Time percentage is out of range"},
    {1004, "ERROR__INVALID_LOCATION", "Location percentage is out of range"},
    {1005, "ERROR__INVALID_SITUATION", "Situation percentage is out of range"},
    {1006, "ERROR__INVALID_CONFIDENCE", "Confidence percentage is out of range"},
    {1007, "ERROR__INVALID_RELIABILITY", "Reliability percentage is out of range"},
    {1008, "ERROR__REFRACTIVITY", "Refractivity is out of range"},
    {1009, "ERROR__FREQUENCY", "Frequency is out of range"},
    {1010, "ERROR__POLARIZATION", "Invalid value for polarization"},
    {1011, "ERROR__EPSILON", "Epsilon is out of range"},
    {1012, "ERROR__SIGMA", "Sigma is out of range"},
    {1013, "ERROR__GROUND_IMPEDANCE",
     "The imaginary portion of the complex impedance is larger than the real portion"},
    {1014, "ERROR__MDVAR", "Invalid value for mode of variability"},
    {1016, "ERROR__EFFECTIVE_EARTH", "Internally computed effective earth radius is invalid"},
    {1017, "ERROR__PATH_DISTANCE", "Path distance is out of range"},
    {1018, "ERROR__DELTA_H", "Delta H (terrain irregularity parameter) is out of range"},
    {1019, "ERROR__TX_SITING_CRITERIA", "Invalid value for TX siting criteria"},
    {1020, "ERROR__RX_SITING_CRITERIA", "Invalid value for RX siting criteria"},
    {1021, "ERROR__SURFACE_REFRACTIVITY_SMALL", "Internally computed surface refractivity value is too small"},
    {1022, "ERROR__SURFACE_REFRACTIVITY_LARGE", "Internally computed surface refractivity value is too large"},
    {kErrTerrainMissing, "ERROR__TERRAIN_MISSING", "Terrain is missing along the path"},
    {kErrPathTooShort, "ERROR__PATH_TOO_SHORT",
     "Path distance is too short: not a finite number greater than zero (single and batch calls), "
     "or under 1 m (sweep)"},
    {kErrNonFiniteElevation, "ERROR__NON_FINITE_ELEVATION",
     "The terrain profile holds a value that is not a finite number"},
    {kErrProfileTooShort, "ERROR__PROFILE_TOO_SHORT", "The terrain profile has fewer than 2 samples"},
    {kErrNonFiniteResult, "ERROR__NON_FINITE_RESULT",
     "The model reported success but the loss is not a finite number"},
    {kErrInvalidZone, "ERROR__INVALID_ZONE", "A zone value is not 1 (sea), 3 (coastal land) or 4 (inland)"},
    {kErrInvalidClutterHeight, "ERROR__INVALID_CLUTTER_HEIGHT", "A clutter height is negative or above 100 m"},
};

inline constexpr CodeInfo kWarnings[] = {
    {0x0001, "WARN__TX_TERMINAL_HEIGHT", "TX terminal height is near its limits"},
    {0x0002, "WARN__RX_TERMINAL_HEIGHT", "RX terminal height is near its limits"},
    {0x0004, "WARN__FREQUENCY", "Frequency is near its limits"},
    {0x0008, "WARN__PATH_DISTANCE_TOO_BIG_1", "Path distance is near its upper limit"},
    {0x0010, "WARN__PATH_DISTANCE_TOO_BIG_2", "Path distance is large - care must be taken with result"},
    {0x0020, "WARN__PATH_DISTANCE_TOO_SMALL_1", "Path distance is near its lower limit"},
    {0x0040, "WARN__PATH_DISTANCE_TOO_SMALL_2", "Path distance is small - care must be taken with result"},
    {0x0080, "WARN__TX_HORIZON_ANGLE", "TX horizon angle is large - small angle approximations could break down"},
    {0x0100, "WARN__RX_HORIZON_ANGLE", "RX horizon angle is large - small angle approximations could break down"},
    {0x0200, "WARN__TX_HORIZON_DISTANCE_1",
     "TX horizon distance is less than 1/10 of the smooth earth horizon distance"},
    {0x0400, "WARN__RX_HORIZON_DISTANCE_1",
     "RX horizon distance is less than 1/10 of the smooth earth horizon distance"},
    {0x0800, "WARN__TX_HORIZON_DISTANCE_2",
     "TX horizon distance is greater than 3 times the smooth earth horizon distance"},
    {0x1000, "WARN__RX_HORIZON_DISTANCE_2",
     "RX horizon distance is greater than 3 times the smooth earth horizon distance"},
    {0x2000, "WARN__EXTREME_VARIABILITIES",
     "One of the provided variabilities is located far in the tail of its distribution"},
    {0x4000, "WARN__SURFACE_REFRACTIVITY",
     "Internally computed surface refractivity value is small - care must be taken with result"},
};

constexpr int kModeNotSet = 0;
constexpr int kModeLineOfSight = 1;
constexpr int kModeDiffraction = 2;
constexpr int kModeTroposcatter = 3;

inline constexpr const char *kModeNames[] = {"not_set", "line_of_sight", "diffraction", "troposcatter"};

inline const CodeInfo *find_error(int code) {
  for (const CodeInfo &c : kErrors) {
    if (c.code == code) return &c;
  }
  return nullptr;
}

// Returns nullptr for a mode outside 0..3.
inline const char *find_mode_name(int mode) {
  if (mode < 0 || mode > 3) return nullptr;
  return kModeNames[mode];
}

}  // namespace topohat
