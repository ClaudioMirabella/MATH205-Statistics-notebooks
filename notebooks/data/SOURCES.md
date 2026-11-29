# Sources of the MATH 205 data sets

Generated from `catalog.json` by the data build of the course: do not edit by hand. Every file keeps the
licence of its source; files generated for the course are CC0. NIST data (when added) are acknowledged
as the NIST licence asks. The SHA-256 of each file is in `catalog.json`.

## attribute_qc_panels.csv - Scratches on 32 painted panels (generated: Poisson model stated)

* **Source:** generated for MATH 205 by datasets/generate/gen_attribute_qc.py
* **Retrieved:** generated 2026-11-27 with numpy 2.5.5
* **Licence:** generated for this course (CC0 1.0)
* **Licence checked:** made for the course
* **Discipline, sessions, notebooks:** manufacturing quality; 29; 20
* **Rows:** 32
* **Generator:** `datasets/generate/gen_attribute_qc.py`, seed 20270705, numpy 2.5.5
* **Columns:**
  * `panel`: 1-32, the panels in order
  * `scratches`: scratches found on the panel
* **Changes made by the course:**
  * none (generated). Poisson, mean 2.5 scratches per panel, 32 panels (drawn after the welds, from the same random stream). The seed is the first from 20270701 that meets the rule of the generator (stated in its parameters). Not data of any real factory or panel

## attribute_qc_welds.csv - Defective welds among 250 inspected on each of 20 days (generated: a special cause on day 14)

* **Source:** generated for MATH 205 by datasets/generate/gen_attribute_qc.py
* **Retrieved:** generated 2026-11-27 with numpy 2.5.5
* **Licence:** generated for this course (CC0 1.0)
* **Licence checked:** made for the course
* **Discipline, sessions, notebooks:** manufacturing quality; 29; 20
* **Rows:** 20
* **Generator:** `datasets/generate/gen_attribute_qc.py`, seed 20270705, numpy 2.5.5
* **Columns:**
  * `day`: 1-20, the days in order
  * `inspected`: welds inspected that day
  * `defective`: welds found defective among them
* **Changes made by the course:**
  * none (generated). Binomial, 250 welds a day, share defective 0.04, except day 14: 0.1 (a new batch of welding wire, a special cause). The seed is the first from 20270701 that meets the rule of the generator (stated in its parameters). Not data of any real factory or weld

## clarke_v1_1946.csv - Flying-bomb impacts in 576 squares of south London (Clarke, 1946)

* **Source:** R.D. Clarke, "An application of the Poisson distribution", Journal of the Institute of Actuaries 72 (1946) 481, doi:10.1017/S0020268100035435.
* **URL:** https://doi.org/10.1017/S0020268100035435
* **Retrieved:** read on 2026-11-28 on the image of the printed page shown by Cambridge Core (SHA-256 37b225165d07c5a89e25e585b706e3a7ef683d20e944d44c89cc13c255f36fc1; kept privately, not published)
* **Licence:** facts: a few published counts, cited; the article itself is not reproduced
* **Licence checked:** 2026-11-28: the article (1946) is not reproduced; only its six counts of squares, published facts, with the citation
* **Discipline, sessions, notebooks:** history of statistics; 12, 26; 10, 18
* **Rows:** 6
* **Transcription:** read on 2026-11-28 on the image of p. 481 (the whole article): the actual numbers of squares 229, 211, 93, 35, 7, 1 add to the printed 576; with them, the Poisson law of mean 537/576 gives exactly the expected numbers Clarke prints (226.74, 211.39, 98.54, 30.62, 7.14, 1.57) and his chi-square 1.17. The page does not print the hits of the one square of '5 and over': the total 537 gives 7
* **Columns:**
  * `hits per square`: flying bombs that fell in one square of 1/4 km^2 (0-4, and '5 or more', printed '5 and over')
  * `squares`: number of the 576 squares with that many hits
* **Changes made by the course:**
  * Clarke's column of expected numbers is not kept (the notebooks compute it)
  * '5 and over' is written '5 or more'

## component_lifetimes.csv - Lifetimes of 150 pumps and 150 valves (generated: Weibull and exponential models stated)

* **Source:** generated for MATH 205 by datasets/generate/gen_component_lifetimes.py
* **Retrieved:** generated 2026-11-27 with numpy 2.5.5
* **Licence:** generated for this course (CC0 1.0)
* **Licence checked:** made for the course
* **Discipline, sessions, notebooks:** mechanical design; 7, 13, 17, 19, 30; 06, 11, 12, 14, 21
* **Rows:** 300
* **Generator:** `datasets/generate/gen_component_lifetimes.py`, seed 20270222, numpy 2.5.5
* **Columns:**
  * `component`: pump or valve
  * `unit`: 1-150 within each component
  * `lifetime [h]` (h): hours until the unit failed, rounded to the hour
* **Changes made by the course:**
  * none (generated). Pumps: Weibull, shape 1.5, scale 3000 h; valves: exponential, mean 4000 h. The seed is the first from 20270218 whose shares of pumps and valves lasting beyond 1000 h lie within 0.5 binomial standard deviations of the model's reliabilities (0.8249 and 0.7788), so that the worked example is not distracted by an unusual draw. Not data of any real pump

## defects_by_shift.csv - 400 defects by shift and type (generated: more dimension defects at night, stated)

* **Source:** generated for MATH 205 by datasets/generate/gen_defects_by_shift.py
* **Retrieved:** generated 2026-11-27 with numpy 2.5.5
* **Licence:** generated for this course (CC0 1.0)
* **Licence checked:** made for the course
* **Discipline, sessions, notebooks:** manufacturing quality; 26; 18
* **Rows:** 12
* **Generator:** `datasets/generate/gen_defects_by_shift.py`, seed 20270633, numpy 2.5.5
* **Columns:**
  * `shift`: day, evening or night: the shift that made the part
  * `defect type`: scratch, dimension, porosity or assembly
  * `count`: defects of that type made by that shift
* **Changes made by the course:**
  * none (generated). Totals day 150, evening 130, night 120; the types of each shift multinomial with the shares of the generator: day and evening (0.40, 0.25, 0.20, 0.15), night (0.30, 0.40, 0.15, 0.15) for scratch, dimension, porosity, assembly. The seed is the first from 20270601 whose three shares of dimension defects lie within 0.5 binomial standard errors of the model. Not data of any real factory

## eurusd_daily.csv - EUR/USD exchange rate and daily log returns, 2015-2024

* **Source:** Board of Governors of the Federal Reserve System (US), U.S. Dollars to Euro Spot Exchange Rate [DEXUSEU] (H.10 release), retrieved from FRED, Federal Reserve Bank of St. Louis
* **URL:** https://fred.stlouisfed.org/series/DEXUSEU
* **Retrieved:** 2026-11-27 (SHA-256 993b5d2500d97ffb4d52701b04e08c6cef27188f1c7fe71c30cc7ac62e3bb49c); snapshot, days 2015-01-01 to 2024-12-31
* **Licence:** Public Domain: Citation Requested (FRED)
* **Licence checked:** 2026-11-27: the series page carries the tag 'Public Domain: Citation Requested'
* **Discipline, sessions, notebooks:** finance; 1, 2, 4, 5, 7, 9, 10, 11, 14, 17, 20, 22, 25, 26, 27; 01, 02, 03, 04, 06, 08, 09, 10, 11, 12, 14, 15, 17, 18, 19
* **Rows:** 2498
* **Columns:**
  * `date`: YYYY-MM-DD, business days with a rate
  * `rate [USD per EUR]` (USD per EUR): noon buying rate in New York
  * `log return [%]` (%): 100 ln(rate / rate of the previous day with a rate)
* **Changes made by the course:**
  * days without a rate (holidays: empty in the source) removed
  * daily log return computed (the first one from the last rate of 2014), rounded to 0.0001

## gnss_fixes.csv - Horizontal errors of 500 fixes of two GNSS receivers (generated: error models stated)

* **Source:** generated for MATH 205 by datasets/generate/gen_gnss_fixes.py
* **Retrieved:** generated 2026-11-27 with numpy 2.5.5
* **Licence:** generated for this course (CC0 1.0)
* **Licence checked:** made for the course
* **Discipline, sessions, notebooks:** navigation; 1, 14, 17, 19, 20, 21, 22; 11, 12, 14, 15
* **Rows:** 1000
* **Generator:** `datasets/generate/gen_gnss_fixes.py`, seed 20270324, numpy 2.5.5
* **Columns:**
  * `receiver`: A (circular errors) or B (an ellipse with a bias north)
  * `fix`: 1-500 within each receiver
  * `east error [m]` (m): east coordinate minus the surveyed one, 0.01 m
  * `north error [m]` (m): north coordinate minus the surveyed one, 0.01 m
* **Changes made by the course:**
  * none (generated). A: east and north normal, mean 0, SD 1.5 m; B: east SD 1 m, north SD 2 m with a bias of 1 m north; all independent (real fixes are correlated in time). The seed is the first from 20270322 whose share of A's fixes within the model's CEP (1.766 m) lies within 0.5 binomial standard deviations of 0.5. Not fixes of any real receiver

## hubble_1929.csv - Distances and radial velocities of 24 extra-galactic nebulae (Hubble, 1929)

* **Source:** E. Hubble, "A relation between distance and radial velocity among extra-galactic nebulae", Proceedings of the National Academy of Sciences 15 (1929) 168-173, Table 1.
* **URL:** https://pmc.ncbi.nlm.nih.gov/articles/PMC522427/
* **Retrieved:** scan received on 2026-11-28 (the article as a PDF from the PubMed Central open archive, PMC522427; SHA-256 bc98cc36e172a76db65988d813510c1fe34b7ba2ea15ccefa2ef413cd6499ba2; kept privately, not published)
* **Licence:** public domain (published before 1930); the numbers are facts
* **Licence checked:** published in the US in 1929: public domain in the US since 2025-01-01; only the table's numbers (facts) are reproduced, with the citation
* **Discipline, sessions, notebooks:** astronomy; 23; 16
* **Rows:** 24
* **Transcription:** read on the page image of Table 1 (rendered from the scan): entry A, then entry B as a second, separate reading with the rows in reverse order; the data build compares them value by value and stops on any difference; the printed checks of the page (privately kept with the scan) are checked too
* **Columns:**
  * `object`: the nebula, as Table 1 names it
  * `distance [Mpc]` (Mpc): Hubble's distance r, in 10^6 parsecs (megaparsecs)
  * `velocity [km/s]` (km/s): the measured radial velocity v, in km/s (positive: receding)
* **Changes made by the course:**
  * only the columns object, r and v of Table 1 are kept; the objects after N. G. C. 6822, printed as numbers only, are written NGC 598, NGC 221, ...; the velocities without their plus signs
  * Hubble's distances are his 1929 values (later found far too small: notebook 16 says so)

## machining_processes.csv - Surface roughness of 10 parts from each of three machining processes (generated)

* **Source:** generated for MATH 205 by datasets/generate/gen_machining_processes.py
* **Retrieved:** generated 2026-11-27 with numpy 2.5.5
* **Licence:** generated for this course (CC0 1.0)
* **Licence checked:** made for the course
* **Discipline, sessions, notebooks:** mechanical design; 27; 19
* **Rows:** 30
* **Generator:** `datasets/generate/gen_machining_processes.py`, seed 20270641, numpy 2.5.5
* **Columns:**
  * `process`: A, B or C
  * `part`: 1-10 within each process
  * `roughness Ra [um]` (um): surface roughness Ra, rounded to 0.01 um
* **Changes made by the course:**
  * none (generated). Normal, means A 1.60, B 1.50, C 1.85 um, the same SD 0.2 um, 10 parts each. The seed is the first from 20270615 whose three means and pooled SD lie within 0.5 standard errors of the model. Not data of any real machine or workshop

## michelson_1879.csv - Michelson's 100 determinations of the speed of light in air (1879)

* **Source:** A.A. Michelson, "Experimental determination of the velocity of light made at the U.S. Naval Academy, Annapolis", Astronomical Papers of the American Ephemeris and Nautical Almanac 1, part 3 (Washington: Bureau of Navigation, Navy Department, 1880), 109-145; table of results pp. 135-138. See also S.M. Stigler, "Do robust estimators deal with real data?", Annals of Statistics 5 (1977) 1055-1098, where these data became known to statisticians.
* **URL:** https://archive.org/details/experimentaldete00mich
* **Retrieved:** scan downloaded and transcribed on 2026-11-27 (scan SHA-256 efec1ab9e8cb12e23f9377a0e8cfb7ca045a422d954de3d7628747ee7857a4a4)
* **Licence:** public domain (published before 1930; US government publication)
* **Licence checked:** 2026-11-27: published 1880 by the US Navy Department (a US government publication, and public domain in the US by age); the numbers are facts
* **Discipline, sessions, notebooks:** physics; 4, 5, 19, 23, 24, 27; 03, 04, 14, 16, 19
* **Rows:** 100
* **Transcription:** transcribed from the scan (pp. 135-138); every value (date, image, temperature, velocity) read a second time on the scan by an independent reviewer on 2026-11-27, no difference; agrees with the totals printed on p. 139 and p. 141 (the mean 299852, the greatest value, the means by image quality, 46/39/15 sets, and of the five sets at 90 degF). Two slips of the source, not used: p. 139 prints 'Least value 299650', but the table (June 18) has 299620, the value kept; and 'speed of rotation 192 (7) ... 299990', while those 7 sets average 299908.6
* **Columns:**
  * `experiment`: block 1-5: the 100 rows in table order, cut into five blocks of 20 (the grouping used by statisticians since Stigler 1977); NOT five experiments or treatments: a block can end in the middle of an evening; date, temperature and image are the real factors
  * `run`: the position (1-20) inside the block
  * `date`: date of the set (1879)
  * `image quality (1-3)`: Michelson's 'distinctness of image': 3 good, 2 fair, 1 poor
  * `temperature [degF]` (degF): temperature, degrees Fahrenheit, as printed
  * `speed [km/s]` (km/s): velocity of light in air, km/s, as printed. Michelson's corrections are not applied: p. 141 adds +12 km/s (temperature) and +80 km/s (vacuum) to the mean 299852, giving 299944 +- 51 km/s (final 299940)
* **Changes made by the course:**
  * only the columns date, distinctness of image, temperature and velocity in air are kept
  * the columns experiment and run (five blocks of 20 in table order) are added
  * dates written as YYYY-MM-DD

## muon_decays.csv - Decay times of 300 stopped muons (generated, idealised: mean lifetime 2.197 us)

* **Source:** generated for MATH 205 by datasets/generate/gen_muon_decays.py
* **Retrieved:** generated 2026-11-27 with numpy 2.5.5
* **Licence:** generated for this course (CC0 1.0)
* **Licence checked:** made for the course
* **Discipline, sessions, notebooks:** physics; 18, 30; 13, 21
* **Rows:** 300
* **Generator:** `datasets/generate/gen_muon_decays.py`, seed 20270511, numpy 2.5.5
* **Columns:**
  * `muon`: 1-300, the order of the decays
  * `decay time [us]` (us): time from the stop to the decay, rounded to 0.001 us
* **Changes made by the course:**
  * none (generated). Exponential decay times with mean 2.197 us (the muon's mean lifetime as tabulated by the Particle Data Group, rounded: a physical constant, cited as such), 300 muons. The seed is the first from 20270510 whose sample mean lies within 0.5 standard errors of 2.197 us. Idealised: no background, no time window, every decay recorded. Not data of any real detector

## newcomb_1882.csv - Newcomb's 66 passage times of light, third series (1882)

* **Source:** S. Newcomb, "Measures of the velocity of light made under direction of the Secretary of the Navy during the years 1880-1882", Astronomical Papers of the American Ephemeris and Nautical Almanac 2, part 3 (Washington: Bureau of Navigation, 1885), Third Series, pp. 187-191; daily means p. 194. Dates: measured in 1882; part 3 printed in 1885 (Nature 34 (1886) p. 170); the scanned volume is dated 1891 on its title page. See also S.M. Stigler, "Do robust estimators deal with real data?", Annals of Statistics 5 (1977) 1055-1098, where these data became known to statisticians.
* **URL:** https://archive.org/details/02aAstronomicalPapersPreparedForTheUse
* **Retrieved:** scan downloaded and transcribed on 2026-11-27 (scan SHA-256 20955cd4c9f881673352259a3059cbaedc99ba7fff1ec169eea138a4c08ab4a6)
* **Licence:** public domain (published before 1930; US government publication)
* **Licence checked:** 2026-11-27: a US Navy publication (1885; volume 1891), public domain in the US; the numbers are facts
* **Discipline, sessions, notebooks:** physics; 5, 18, 30; 04, 13, 21
* **Rows:** 66
* **Transcription:** transcribed from the scan (pp. 187-191); every value (date, observer, time, weight) read a second time on the scan by an independent reviewer on 2026-11-27, no difference; the weighted daily means agree with the 13 daily means printed on p. 194 within 1 ns
* **Columns:**
  * `date`: date of the measures (1882)
  * `observer`: Newcomb or Holcombe
  * `pair of sets`: the pair of sets in the order of the day (the table gives one time per pair)
  * `passage time - 24800 [ns]` (ns): time for light to go to the Washington Monument mirror and back, minus 24800 ns (24.828 microseconds is 28)
  * `weight (Newcomb)`: the weight Newcomb gave the result (0: rejected)
* **Changes made by the course:**
  * the time of passage (millionths of a second) written as nanoseconds minus 24800, as in Stigler (1977)
  * only the date, observer, order, time and weight are kept

## pendulum_lab.csv - A pendulum laboratory: 3 operators, 8 lengths, 10 swings timed twice

* **Source:** generated for MATH 205 by datasets/generate/gen_pendulum_lab.py
* **Retrieved:** generated 2026-11-27 with numpy 2.5.5
* **Licence:** generated for this course (CC0 1.0)
* **Licence checked:** made for the course
* **Discipline, sessions, notebooks:** physics; 4, 10, 22; 01, 03, 09, 15
* **Rows:** 48
* **Generator:** `datasets/generate/gen_pendulum_lab.py`, seed 20270205, numpy 2.5.5
* **Columns:**
  * `trial`: 1-48 in the order of the session
  * `operator`: A, B or C
  * `length [m]` (m): length of the pendulum
  * `period of 10 swings [s]` (s): stopwatch time of 10 full swings
* **Changes made by the course:**
  * none (generated)

## photon_counts.csv - Photon counts of 1-s exposures: empty sky and a faint star (generated: Poisson rates stated)

* **Source:** generated for MATH 205 by datasets/generate/gen_photon_counts.py
* **Retrieved:** generated 2026-11-27 with numpy 2.5.5
* **Licence:** generated for this course (CC0 1.0)
* **Licence checked:** made for the course
* **Discipline, sessions, notebooks:** astronomy; 12, 17, 21, 26; 10, 12, 15, 18
* **Rows:** 400
* **Generator:** `datasets/generate/gen_photon_counts.py`, seed 20270307, numpy 2.5.5
* **Columns:**
  * `exposure`: 1-400, the order of the exposures
  * `target`: sky (empty sky) or star (the star in the aperture)
  * `counts [photons]` (photons): photons counted in one 1-s exposure
* **Changes made by the course:**
  * none (generated). Sky: Poisson, mean 4; star: Poisson, mean 10 (star plus sky); 200 exposures each. The seed is the first from 20270301 whose two sample means lie within 0.5 standard errors of the rates. Not data of any real camera or star

## planets_nasa.csv - The planets (and Pluto): distance, period, mass, diameter

* **Source:** D.R. Williams, Planetary Fact Sheet - Metric, NASA Space Science Data Coordinated Archive (NSSDCA)
* **URL:** https://nssdc.gsfc.nasa.gov/planetary/factsheet/
* **Retrieved:** 2026-11-27 (page SHA-256 4eec48c665260ca52ba0fcefe30bfb0a04fba2fff28c4a5f4236f0b6dad81518)
* **Licence:** US government work (public domain)
* **Licence checked:** 2026-11-27: a NASA web page (US government work); the page carries no notice
* **Discipline, sessions, notebooks:** astronomy; 5, 23, 24; 04, 16
* **Rows:** 9
* **Column definitions:** https://nssdc.gsfc.nasa.gov/planetary/factsheet/planetfact_notes.html
* **Columns:**
  * `body`: name
  * `type`: planet, or dwarf planet (Pluto)
  * `mass [10^24 kg]` (10^24 kg): mass, as printed on the sheet (the notes: the mass of the planet in 10^24 kg)
  * `diameter [km]` (km): equatorial diameter (the notes: the diameter at the equator)
  * `distance from the Sun [10^6 km]` (10^6 km): average distance from the Sun, the semi-major axis (the notes)
  * `orbital period [d]` (d): time in Earth days to orbit the Sun (the notes: from one vernal equinox to the next)
* **Changes made by the course:**
  * four rows of the fact sheet kept (mass, diameter, distance from the Sun, orbital period)
  * the Moon left out (it orbits the Earth); Pluto kept and marked 'dwarf planet'
  * thousands separators removed; every other digit as printed (0.330, 88.0, 228.0 keep their trailing zeros: the significant figures of the sheet)

## raw_eurusd_daily.csv - EUR/USD as delivered by FRED, 2015-2024 (raw: empty cells on holidays)

* **Source:** Board of Governors of the Federal Reserve System (US), U.S. Dollars to Euro Spot Exchange Rate [DEXUSEU] (H.10 release), retrieved from FRED, Federal Reserve Bank of St. Louis
* **URL:** https://fred.stlouisfed.org/series/DEXUSEU
* **Retrieved:** 2026-11-27 (SHA-256 993b5d2500d97ffb4d52701b04e08c6cef27188f1c7fe71c30cc7ac62e3bb49c); snapshot, days 2015-01-01 to 2024-12-31
* **Licence:** Public Domain: Citation Requested (FRED)
* **Licence checked:** 2026-11-27: the series page carries the tag 'Public Domain: Citation Requested'
* **Discipline, sessions, notebooks:** finance; 4; 01
* **Rows:** 2609
* **Columns:**
  * `observation_date`: YYYY-MM-DD
  * `DEXUSEU`: USD per EUR; empty on days without a rate
* **Changes made by the course:**
  * the rows of 2015-01-01 ... 2024-12-31 of the downloaded file, unchanged (header included)

## raw_pendulum_lab.csv - The pendulum laboratory as typed in (raw: with problems to find)

* **Source:** generated for MATH 205 by datasets/generate/gen_pendulum_lab.py
* **Retrieved:** generated 2026-11-27 with numpy 2.5.5
* **Licence:** generated for this course (CC0 1.0)
* **Licence checked:** made for the course
* **Discipline, sessions, notebooks:** physics; 4; 01
* **Rows:** 48
* **Generator:** `datasets/generate/gen_pendulum_lab.py`, seed 20270205, numpy 2.5.5
* **Columns:**
  * `trial`: as pendulum_lab, read as text
  * `operator`: as pendulum_lab, read as text
  * `length [m]` (m): as pendulum_lab, read as text
  * `period of 10 swings [s]` (s): as pendulum_lab, read as text
* **Changes made by the course:**
  * the clean rows with planted problems: two decimal commas, one 'n/a', one unit in a cell, one length in centimetres, one time with a wrong sign (which rows: in the instructor's private answer key, not published)

## raw_usgs_earthquakes.csv - Earthquakes of magnitude 5 or more in 2024, as delivered by USGS (raw)

* **Source:** U.S. Geological Survey, Earthquake Hazards Program, ANSS Comprehensive Catalog (ComCat): events located by USGS and by the other ANSS networks, distributed by USGS ComCat
* **URL:** https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&starttime=2024-01-01&endtime=2025-01-01&minmagnitude=5&orderby=time-asc
* **Retrieved:** 2026-11-27 (SHA-256 ec48723850ac5195923edf57833b38926f3afb69e57c7c613b39a03105e6aec8); snapshot of 2024, M >= 5
* **Licence:** US government work (public domain)
* **Licence checked:** 2026-11-27: 'USGS-authored or produced data and information are considered to be in the U.S. Public Domain'
* **Discipline, sessions, notebooks:** physics; 12, 13, 26; 10, 11, 18
* **Rows:** 1507
* **Columns:**
  * `time` (UTC): as documented by USGS ComCat; the unit is in the documentation only, not in the file
  * `latitude` (deg): as documented by USGS ComCat; the unit is in the documentation only, not in the file
  * `longitude` (deg): as documented by USGS ComCat; the unit is in the documentation only, not in the file
  * `depth` (km): as documented by USGS ComCat; the unit is in the documentation only, not in the file
  * `mag`: as documented by USGS ComCat; the unit is in the documentation only, not in the file
  * `magType`: as documented by USGS ComCat; the unit is in the documentation only, not in the file
  * `nst`: as documented by USGS ComCat; the unit is in the documentation only, not in the file
  * `gap` (deg): as documented by USGS ComCat; the unit is in the documentation only, not in the file
  * `dmin` (deg): as documented by USGS ComCat; the unit is in the documentation only, not in the file
  * `rms` (s): as documented by USGS ComCat; the unit is in the documentation only, not in the file
  * `net`: as documented by USGS ComCat; the unit is in the documentation only, not in the file
  * `id`: as documented by USGS ComCat; the unit is in the documentation only, not in the file
  * `updated` (UTC): as documented by USGS ComCat; the unit is in the documentation only, not in the file
  * `place`: as documented by USGS ComCat; the unit is in the documentation only, not in the file
  * `type`: as documented by USGS ComCat; the unit is in the documentation only, not in the file
  * `horizontalError` (km): as documented by USGS ComCat; the unit is in the documentation only, not in the file
  * `depthError` (km): as documented by USGS ComCat; the unit is in the documentation only, not in the file
  * `magError`: as documented by USGS ComCat; the unit is in the documentation only, not in the file
  * `magNst`: as documented by USGS ComCat; the unit is in the documentation only, not in the file
  * `status`: as documented by USGS ComCat; the unit is in the documentation only, not in the file
  * `locationSource`: as documented by USGS ComCat; the unit is in the documentation only, not in the file
  * `magSource`: as documented by USGS ComCat; the unit is in the documentation only, not in the file
* **Changes made by the course:**
  * place names written in plain ASCII (93 lines; only the column place changed): 73 letters with accents written without them (a with macron -> a), 2 dotless i written i (Kovancilar, Pazarcik), and 27 curly quotation marks (okina, soft sign) written as the plain apostrophe ' ('Ohonua, Ust'-Kamchatsk); no character deleted

## rutherford_geiger_1910.csv - Alpha particles counted in 2608 intervals of 7.5 s (Rutherford and Geiger, 1910)

* **Source:** E. Rutherford and H. Geiger, "The probability variations in the distribution of alpha particles" (with a note by H. Bateman), The London, Edinburgh and Dublin Philosophical Magazine and Journal of Science, series 6, vol. 20 (1910) 698-707; Table I, p. 701.
* **URL:** https://archive.org/details/londonedinburg6201910lond
* **Retrieved:** scan downloaded and transcribed on 2026-11-28 (the article's pages, SHA-256 34aba4b784cde2528821ef841e5c1a6bac05b4d4e9b5da8d5c245914cd25ef8a, cut from the archive.org scan of the volume)
* **Licence:** public domain (published before 1930); the numbers are facts
* **Licence checked:** 2026-11-28: published in London in 1910, public domain in the US by age (before 1930); its authors died in 1937 (Rutherford), 1945 (Geiger) and 1946 (Bateman), more than 70 years ago; the counts are facts
* **Discipline, sessions, notebooks:** physics; 12, 18, 26; 10, 13, 18
* **Rows:** 15
* **Transcription:** read on 2026-11-28 on the scan of p. 701 (Table I, printed sideways; the text layer of the scan garbles it): the row 'Sum' (entry A) and, separately, the rows I-IV with their printed numbers of particles and intervals (entry B). The rows I-IV add up to the row Sum in every column, each row gives its printed totals (3179, 2334, 2373, 2211 particles; 792, 596, 632, 588 intervals), and the Sum gives the printed 10097 particles, 2608 intervals and average 3.87 (also in the text, p. 702); the printed 'theoretical values' for 0-9 particles agree with 2608 P(X = k) for a Poisson law of mean 3.87 within one interval
* **Columns:**
  * `particles per interval`: alpha particles counted in one interval of 7.5 s (one eighth of a minute)
  * `intervals`: number of intervals with that many particles
* **Changes made by the course:**
  * only the row 'Sum' of Table I is kept (the rows I-IV are four parts of the same count)
  * the printed 'theoretical values' are not kept (the notebooks compute them)

## sensor_trials.csv - Calibration passes of a search radar over a life raft at sea (generated: model stated)

* **Source:** generated for MATH 205 by datasets/generate/gen_sensor_trials.py
* **Retrieved:** generated 2026-11-27 with numpy 2.5.5
* **Licence:** generated for this course (CC0 1.0)
* **Licence checked:** made for the course
* **Discipline, sessions, notebooks:** remote sensing; 8, 21, 22; 07, 15
* **Rows:** 1000
* **Generator:** `datasets/generate/gen_sensor_trials.py`, seed 20270229, numpy 2.5.5
* **Columns:**
  * `trial`: 1-1000, the order of the passes
  * `raft present`: 1 if the life raft was in the test area, 0 if not
  * `signal [noise sd]` (noise sd): radar signal in standard deviations of the sea noise, rounded to 0.01
* **Changes made by the course:**
  * none (generated). Signal = standard normal noise + 2.5 x raft present; 500 passes with the raft, 500 without, in random order. The alarm threshold of notebook 07, 1.5, is not stored (the notebook computes the alarms). The seed is the first from 20270225 whose shares of alarms at 1.5 with and without the raft lie within 0.5 binomial standard deviations of the model's 0.8413 and 0.0668. Textbook-level: not data of any real radar

## shaft_diameters.csv - Diameters of 125 turned shafts in 25 subgroups of 5 (generated: process and shift stated)

* **Source:** generated for MATH 205 by datasets/generate/gen_shaft_diameters.py
* **Retrieved:** generated 2026-11-27 with numpy 2.5.5
* **Licence:** generated for this course (CC0 1.0)
* **Licence checked:** made for the course
* **Discipline, sessions, notebooks:** quality; 1, 14, 17, 18, 19, 20, 21, 28, 29; 11, 12, 13, 14, 15, 20
* **Rows:** 125
* **Generator:** `datasets/generate/gen_shaft_diameters.py`, seed 20270322, numpy 2.5.5
* **Columns:**
  * `subgroup`: 1-25, in the order of production
  * `item`: 1-5 within the subgroup
  * `diameter [mm]` (mm): measured diameter, rounded to 0.001 mm
* **Changes made by the course:**
  * none (generated). Normal, SD 0.010 mm; mean 25.000 mm for subgroups 1-18, then 25.012 mm (the errors are drawn before the shift is added). Specification 25.000 +- 0.025 mm. The seed is the first from 20270315 whose subgroups 1-18 have a mean and an SD within 0.5 standard errors of the model. Not measurements of any real shaft

## spring_calibration.csv - Calibration of a spring with ten known loads, each twice (generated: Hooke's law stated)

* **Source:** generated for MATH 205 by datasets/generate/gen_spring_calibration.py
* **Retrieved:** generated 2026-11-27 with numpy 2.5.5
* **Licence:** generated for this course (CC0 1.0)
* **Licence checked:** made for the course
* **Discipline, sessions, notebooks:** physics; 24; 16
* **Rows:** 20
* **Generator:** `datasets/generate/gen_spring_calibration.py`, seed 20270528, numpy 2.5.5
* **Columns:**
  * `reading`: 1-20, the order of the readings
  * `load [N]` (N): the known load hung on the spring
  * `extension [mm]` (mm): the extension read on the ruler, to 0.1 mm
* **Changes made by the course:**
  * none (generated). Extension = 1.5 + 4.8 x load + normal error with SD 0.3 mm (a spring of 208.33 N/m with a pointer zero offset of 1.5 mm), rounded to 0.1 mm; the loads 0.5-5 N, each 2 times. The seed is the first from 20270523 whose fitted slope and residual SD lie within 0.5 standard errors of the model. Not data of any real spring or balance

## stock_and_market.csv - Daily returns of a market index and two stocks, 500 days (generated: betas stated)

* **Source:** generated for MATH 205 by datasets/generate/gen_stock_and_market.py
* **Retrieved:** generated 2026-11-27 with numpy 2.5.5
* **Licence:** generated for this course (CC0 1.0)
* **Licence checked:** made for the course
* **Discipline, sessions, notebooks:** finance; 10, 25; 09, 17
* **Rows:** 500
* **Generator:** `datasets/generate/gen_stock_and_market.py`, seed 20270478, numpy 2.5.5
* **Columns:**
  * `day`: 1-500, trading days in order
  * `market return [%]` (%): daily return of the market index, rounded to 0.01 %
  * `stock A return [%]` (%): daily return of stock A, rounded to 0.01 %
  * `stock B return [%]` (%): daily return of stock B, rounded to 0.01 %
* **Changes made by the course:**
  * none (generated). Market: normal, mean 0.04 %, SD 1 %; A = 0.01 + 1.2 market + noise of SD 1.5 %; B = 0.02 + 0.6 market + noise of SD 1.2 %; so SD(A) = 1.9209, SD(B) = 1.3416, Cov(A, B) = 0.72, Corr = 0.2794. The seed is the first from 20270308 whose market mean, stock means, stock SDs and correlation all lie within 0.5 standard errors of the model. Not returns of any real stock or index

## us_unemployment_inflation.csv - US unemployment rate and inflation, monthly 1948-2024

* **Source:** U.S. Bureau of Labor Statistics, Unemployment Rate [UNRATE] and Consumer Price Index for All Urban Consumers: All Items in U.S. City Average [CPIAUCSL], retrieved from FRED, Federal Reserve Bank of St. Louis
* **URL:** https://fred.stlouisfed.org/series/UNRATE ; https://fred.stlouisfed.org/series/CPIAUCSL
* **Retrieved:** UNRATE 2026-11-27 (SHA-256 fb669461abc34e00324b940be6bad1c7f89117652f28587196a7b8bf4a9f56a1); CPIAUCSL 2026-11-27 (SHA-256 c9be2d4909ffd28d91f07df5d113151b0fe7ba602144ee6fd453d3bc8426efde); snapshot, months 1948-01 to 2024-12
* **Licence:** Public Domain: Citation Requested (FRED)
* **Licence checked:** 2026-11-27: both series pages carry the tag 'Public Domain: Citation Requested'
* **Discipline, sessions, notebooks:** economics; 4, 5, 7, 25; 03, 04, 06, 17
* **Rows:** 924
* **Columns:**
  * `month`: YYYY-MM
  * `unemployment rate [%]` (%): seasonally adjusted, per cent of the labour force
  * `CPI [index 1982-84 = 100]` (index 1982-84 = 100): seasonally adjusted consumer price index
  * `inflation over 12 months [%]` (%): 100 (CPI / CPI twelve months earlier - 1), computed by the course
* **Changes made by the course:**
  * the two series joined by month; cut to 1948-01 ... 2024-12
  * inflation over 12 months computed from the CPI and rounded to 0.01
