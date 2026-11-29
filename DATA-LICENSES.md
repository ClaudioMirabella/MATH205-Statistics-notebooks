# Licences of the data

Each file of `notebooks/data/` keeps the terms of its source. The full provenance of every file
(citation, address, date of the download or of the transcription, licence, how the licence was
checked, what the course changed, SHA-256) is in `notebooks/data/SOURCES.md` and, machine-readable,
in `notebooks/data/catalog.json`.

| Kind of source | Licence | Files |
|---|---|---|
| Historical publications of the US Navy (1880, 1885), transcribed from the scans | public domain (US government publications; published before 1930); the numbers are facts | `michelson_1879.csv`, `newcomb_1882.csv` |
| US government web pages and services (NASA, USGS) | US government work, public domain | `planets_nasa.csv`, `raw_usgs_earthquakes.csv` |
| FRED, Federal Reserve Bank of St. Louis (series of the US BLS and of the Federal Reserve) | "Public Domain: Citation Requested": please cite the source as in `SOURCES.md` | `us_unemployment_inflation.csv`, `eurusd_daily.csv`, `raw_eurusd_daily.csv` |
| A historical publication of 1910 (Philosophical Magazine), transcribed from the scan | public domain (published before 1930); the numbers are facts | `rutherford_geiger_1910.csv` |
| A historical publication of 1929 (Proceedings of the National Academy of Sciences), transcribed from the scan | public domain in the US (published 1929); the numbers are facts | `hubble_1929.csv` |
| A journal article of 1946 (Journal of the Institute of Actuaries) | six published counts (facts), cited; the article itself is not reproduced | `clarke_v1_1946.csv` |
| Generated for the course by the scripts in `datasets/generate/` (fixed seeds) | CC0 1.0 | `pendulum_lab.csv`, `raw_pendulum_lab.csv`, `component_lifetimes.csv`, `sensor_trials.csv`, `photon_counts.csv`, `stock_and_market.csv`, `shaft_diameters.csv`, `gnss_fixes.csv`, `muon_decays.csv`, `spring_calibration.csv`, `machining_processes.csv`, `attribute_qc_welds.csv`, `attribute_qc_panels.csv`, `defects_by_shift.csv` |

When you use a file, cite its source as given in `SOURCES.md`. No data of the course books are in
this repository.
