# Forensic and technical assessment of the supplied motor-monitoring data

**Prepared by Manus AI | 4 December 2026**

## Executive summary

The archive contains **two distinct research datasets**, not one combined experiment. The 80 MATLAB files are Paderborn Bearing DataCenter recordings for the same bearing code, K001, at four operating settings. Paderborn’s benchmark classifies K001 as healthy. These records support signal-processing and healthy-condition/operating-condition exploration, but not supervised bearing-fault classification. The CSV and related text logs belong to a separate 2025 inverter-driven PMSM fault dataset by Bacha and co-authors, with F0–F8 inverter classes and 10 Hz acquisition. It is not an EV vehicle test and is not compatible with a 12 V brushed-DC motor model without new prototype data. [1] [2] [3] [4]

The forensic scan found 101 files: 80 MATLAB recordings, four CSVs, two PDFs and 15 text files. All MAT recordings loaded. The detailed inventories document every archive path and hash, MATLAB structure, channel, dimension, sample count, time-vector mapping, calculated rate, missing/non-finite values and every CSV column’s dtype, missingness, unique count/range, units/caveats and role. No separate audit report was present in the ZIP.

The immediate implementation decision is **do not train a prototype fault classifier from either research dataset**. Preserve the original files. First validate the measurement chain and collect an explicitly labeled baseline dataset from the actual 12 V brushed motor, ESP32, INA219, MPU6050, DS18B20 and RPM sensor. The research datasets can guide feature ideas and audit/validation practices. They cannot provide prototype-specific thresholds, current/temperature/RPM limits, or trained parameters.

## Provenance: the archive holds two different experiments

### MATLAB recordings: Paderborn bearing benchmark

The MATLAB filename groups are `N09_M07_F10_K001`, `N15_M01_F10_K001`, `N15_M07_F04_K001` and `N15_M07_F10_K001`, with suffixes `_1`–`_20`. The Paderborn University Bearing DataCenter describes a benchmark with synchronized motor-current and vibration signals, supporting speed, torque, radial load and temperature; four operating settings; and 20 four-second MATLAB recordings per bearing-setting. Its official condition table maps the supplied condition names to their engineering values. [1] [2]

The benchmark paper is by Christian Lessmeier, James Kuria Kimotho, Detmar Zimmer and Walter Sextro of Paderborn University. It describes a 425 W Hanning SD4CDu8S-009 permanent-magnet synchronous motor, KEB Combivert 07F5E inverter and a bearing test rig. The paper gives nominal motor ratings of 3,000 rpm, 1.35 Nm and 2.3 A and reports 16 kHz inverter switching; the benchmark settings are the lower conditions tabulated below. It does not state the Hanning motor supply voltage in the reviewed source. The paper describes 64 kHz motor-current and bearing-housing vibration acquisition. The supplied `data/measuring_log_K001.pdf` adds the instrumentation and rates: 64 kHz for current and vibration, 4 kHz for mechanical variables, and 1 Hz for temperature. It lists a LEM current transformer with a 25 kHz Bessel filter, Lorenz load cell, Magtrol speed/torque shaft, PCB 336C04 accelerometer rated 100 mV/g, Kistler charge amplifier and Phoenix Contact temperature transducer. Current reflects the electrical drive response; housing acceleration is a mechanical response to bearing/rig vibration; speed, torque and radial force describe operating/load state; temperature is a slow thermal context measurement. The exact Kistler model suffix differs between the supplied log (Type 5015) and paper (Type 5015A); resolve with the dataset creator before relying on that detail. [3]

The actual benchmark conditions represented by the four filename groups are:

| Filename condition token | Rotational speed | Load torque | Radial force |
|---|---:|---:|---:|
| `N09_M07_F10` | 900 rpm | 0.7 Nm | 1,000 N |
| `N15_M01_F10` | 1,500 rpm | 0.1 Nm | 1,000 N |
| `N15_M07_F04` | 1,500 rpm | 0.7 Nm | 400 N |
| `N15_M07_F10` | 1,500 rpm | 0.7 Nm | 1,000 N |

These values are the official table entries; the letters therefore encode speed (`N`), torque (`M`) and radial force (`F`). In these MAT filenames, `F10` means 1,000 N radial force. It is **not** a CSV fault class. [2]

The supplied `data/K001.pdf` identifies K001 as an IBU 6203 deep-groove ball bearing. Lessmeier et al. classify K001 as healthy in Table 8. Thus the 80 MAT files are four operating conditions × 20 recordings of a healthy-bearing identifier, not 80 different faults. [3]

### CSV and text logs: separate inverter-fault dataset

The CSV schema (`Ia`, `Ib`, `VDC`, `IDC`, `T1`–`T3`, `VD`, `FDD`) and HB fault filenames match Bacha, El Idrissi, Janati Idrissi and Lmai’s 2025 Data in Brief article, “Comprehensive dataset for fault detection and diagnosis in inverter-driven permanent magnet synchronous motor systems,” DOI `10.1016/j.dib.2025.111286`. The authors report 10,892 samples acquired at 10 Hz from a custom low-voltage apparatus in Casablanca, Morocco. The setup uses a 15 V DC supply, six IRF540N MOSFETs arranged as three half-bridges, Arduino-based acquisition/control, and a PMSM converted from a DENSO car alternator. The article gives six pole pairs, 0.3 Ω stator resistance, star winding and 6,000 rpm nominal speed; the test speed was controlled at 10 rad/s, approximately 95.5 rpm. This is a laboratory inverter-fault experiment, not evidence of vehicle-level EV testing. [4]

The article’s Table 1 identifies the eight original channels as two phase-current channels, DC-bus voltage/current, three half-bridge thermistor channels and a driver-voltage channel. Current channels describe electrical behavior; DC-bus voltage/current give supply-side context; T1–T3 monitor three inverter half-bridges, not motor temperature. These original sensor readings are 10-bit ADC codes (nominally 0–1023); the paper describes ACS712 current sensing and 10k NTC thermistors. Table 2 gives F0–F8 classes and counts. The exact match between label blocks and named source text logs is independently confirmed in the supplied files by row-for-row signal equality and matching distinct class counts. The paper names the scenario files and class definitions separately, but does not present a direct filename-to-F-code crosswalk table. The local crosswalk is therefore high-confidence file evidence corroborated by the paper, not an explicitly printed mapping. The article’s S2/S3/S5/S6 switch-location notation is not explicitly cross-referenced to the HB1/HB2/HB3 filenames; do not invent a general mapping between them. [4]

The Zenodo record linked by the article is DOI `10.5281/zenodo.14482932`; it identifies an earlier record `10.5281/zenodo.13974503` as a previous version. The currently displayed Zenodo record has a version-description inconsistency (the page label and description do not match), so cite the record DOI and artifact version rather than silently resolving it. [5]

There is no evidence that the Paderborn MATLAB files and Bacha CSV share an experiment. The motors, rigs, fault targets, sensors, sampling rates and label systems differ. Their codes are unrelated: Paderborn `N/M/F` are operating-condition fields; CSV `F0–F8` are inverter-state/fault labels. [1] [2] [3] [4]

## Filename and label decoding

### Paderborn filename tokens

| Token | Verified meaning | Evidence and confidence |
|---|---|---|
| `N09` | 900 rpm | Official operating-condition table; high confidence. [2] |
| `N15` | 1,500 rpm | Official operating-condition table; high confidence. [2] |
| `M01` | 0.1 Nm load torque | Official operating-condition table; high confidence. [2] |
| `M07` | 0.7 Nm load torque | Official operating-condition table; high confidence. [2] |
| `F04` | 400 N radial force | Official operating-condition table; high confidence. [2] |
| `F10` | 1,000 N radial force | Official operating-condition table; high confidence. [2] |
| `K001` | Bearing identifier. K001 is classified healthy; supplied profile identifies IBU 6203. Meaning of the letter `K` itself is unknown. [3] |
| `_1`–`_20` | Suffixes occur 1–20 times per condition. Their exact semantic definition is **UNKNOWN**; likely a measurement index, but this is not stated by the consulted official sources. [1] |

### CSV F0–F8 labels

| FDD code | Local source-log crosswalk | Paper’s class description | Rows | Share |
|---|---|---|---:|---:|
| F0 | `NORMAL_OP` | No fault / normal | 4,295 | 39.4% |
| F1 | `HB2_HIGH_SIDE_OC` | S3 high-side open circuit | 692 | 6.4% |
| F2 | `HB3_LOW_SIDE_OC` | S6 low-side open circuit | 1,122 | 10.3% |
| F3 | `HB1_LOW_SIDE_SC` | S2 low-side short circuit | 407 | 3.7% |
| F4 | `HB2_HIGH_SIDE_SC` | S3 high-side short circuit | 341 | 3.1% |
| F5 | `HB3_HIGH_SIDE_SC` | S5 high-side short circuit | 412 | 3.8% |
| F6 | `HB1_OVER_TEMP` | HB1 overheating | 854 | 7.8% |
| F7 | `HB1&2_OVER_TEMP` | HB1 and HB2 overheating | 1,735 | 15.9% |
| F8 | `HB3_OVER_TEMP` | HB3 overheating | 1,034 | 9.5% |

The largest-to-smallest class count ratio is about 12.6:1. A row-level split would also risk placing temporally adjacent measurements and the same source-log segment in both training and test sets. Counts describe labelled samples, not independent runs. [4]

## Forensic file and signal audit

The ZIP contains 101 non-directory files: 80 MAT, four CSV, two PDF and 15 TXT. All 80 MAT files loaded as MATLAB v5 structs. Each has one top-level scalar struct named for the recording, with fields `Info`, `X`, `Y` and `Description`; `Info` contains revision and measurement ID fields. Every file contains three time bases (`X(1).Data`–`X(3).Data`) and seven `Y` channel structs. Each `Y(i).XIndex` points to the associated time vector. Do not assume a shared equally spaced array index is the authoritative timebase: use the stored timestamp vector.

Across files, the seven channels and observed dimensions are:

| Channel | Per-recording data length | Timebase | Nominal rate in supplied log | Calculated rate / units |
|---|---:|---|---:|---|
| force | 16,001–16,008 | `X(1).Data`, mechanical | 4 kHz | Median-positive-Δt estimate around 4,003.35 Hz; MAT `Unit` field empty |
| phase_current_1 | 256,000–261,196 | `X(2).Data`, HostService | 64 kHz | Median-positive-Δt estimate 63,188–64,943 Hz; MAT `Unit` field empty |
| phase_current_2 | 256,000–261,196 | `X(2).Data`, HostService | 64 kHz | Same calculated timebase range; MAT `Unit` field empty |
| speed | 16,001–16,008 | `X(1).Data`, mechanical | 4 kHz | Median-positive-Δt estimate around 4,003.35 Hz; MAT `Unit` field empty |
| temp_2_bearing_module | 5 | `X(3).Data`, temperature | 1 Hz | Median-positive-Δt estimate about 1 Hz; MAT `Unit` field empty |
| torque | 16,001–16,008 | `X(1).Data`, mechanical | 4 kHz | Median-positive-Δt estimate around 4,003.35 Hz; MAT `Unit` field empty |
| vibration_1 | 256,000–261,196 | `X(2).Data`, HostService | 64 kHz | Median-positive-Δt estimate 63,188–64,943 Hz; MAT `Unit` field empty |

All signal arrays are numeric doubles. All 560 file-channel combinations have finite values in the audit; no NaN or ±infinity was found. The calculated rates are not identical to nominal raster labels because timestamp intervals and sample counts vary; the accompanying timebase inventory reports each file’s timestamp start/end, interval statistics, sample count, span-derived rate and median-interval rate. Sampling-rate calculation is documented there as `(N−1)/(t_last−t_first)` and checked independently as `1/median(positive Δt)`. The actual array dimensions, timestamps and per-file parse status are in the signal/timebase CSVs. The small MAT `Unit` fields are empty, so signal values must not be treated as calibrated engineering units based only on their names. [1] [3]

The CSV audit covers all 78 column/file combinations across four CSV files. The three core CSV variants each have 10,892 data rows, identical FDD sequences and identical class counts. `dataset CSV.csv` contains the eight raw sensor channels plus FDD. `converted_dataset.csv` and `converted_dataset-2.csv` are derived exports of the same sample sequence, not independent datasets. The article’s 10,892 count matches the local data rows; a count of 10,893 is the physical line count including the header, not an extra sample. [4]

`motor_all_uploaded_data.csv` has 50,609 rows and 34 columns. It is a mixed aggregation of raw channels, converted exports, raw-log records and calibration material, with source-dependent missingness and row types. It is not one homogeneous trainable table. Keep provenance fields; do not pool this aggregate with its constituent files and count it as new evidence.

The original `dataset CSV.csv` channels are raw Arduino 10-bit ADC codes (nominally 0–1023), not amperes, volts or degrees Celsius. The paper’s Table 1 documents sensor types and ranges. The converted exports require particular caution. The author’s published conversion script creates timestamps from row index at 0.1 s intervals and applies a current-sensor conversion function to the VDC and VD channels before multiplying by 100. It also calculates phase imbalance with a signed denominator and normalizes by a current estimate that can equal zero. The local audit finds negative and implausible-scale VDC/VD values, infinite imbalance and normalized ratios, and missing values at the start of rolling/derivative features. The paper’s own Table 4 reports the same negative VDC range, despite the described 15 V supply. This is evidence of a conversion or definition needing reconciliation, not proof of a specific wiring cause. Treat the script-generated timestamp as synthetic row-index time, not original wall-clock timing; keep raw counts and do not use suspect engineered fields until recalculated from confirmed sensor equations and boundaries. [4] [6]

## Measurement interpretation and ML readiness

### Paderborn MAT files

Use the four K001 groups for exploratory healthy-state signal analysis, operating-condition characterization, time/frequency feature extraction and data-pipeline testing. Do not train a bearing-fault classifier from these files alone: the supplied bearing identifier is classified healthy, and no fault label variation is present within these 80 files. A classifier separating the four conditions would learn the condition setting, not bearing health. Speed, torque and radial-force metadata are confounders and must be treated explicitly. [2] [3]

The benchmark literature supports studying both vibration and motor current, but not treating them as interchangeable. Lessmeier et al. report that current-based bearing classification was lower than vibration-based classification in their benchmark and that transfer from artificial to real damage affected accuracy. More recent work explores fault-specific PMSM current signatures and residual-based inverter diagnosis; these methods depend on motor, controller and operating point. They motivate hypotheses, not transferable thresholds or trained weights. [3] [11] [12]

A reasonable exploratory feature set includes time-domain RMS, standard deviation, peak-to-peak, crest factor, kurtosis and skewness; spectral or order-domain summaries; and envelope/wavelet or STFT summaries for vibration where sensor scaling and anti-aliasing are understood. Compare against simple linear or tree baselines before considering deep networks. A 1-D CNN can be a secondary experiment only when the number of independent recordings supports it. Hundreds of overlapping windows extracted from the same four-second recording do not create hundreds of independent trials.

### Bacha CSV

The CSV may support an exploratory, dataset-specific classification exercise after source segments, channel conversions, temporal ordering and acquisition boundaries are documented. It is not suitable for a prototype fault classifier. The class-label sequence aligns exactly with the supplied source logs, and each class is represented by a bounded segment in the packaged files. A random row split can put near-neighbor samples or the same run signature into both partitions. If the dataset consists of one source segment per fault class, a held-out-file split cannot both exclude the run and retain that class in training. Obtain independent repeated runs before claiming new-run generalization.

At 10 Hz, the interval is 0.1 s. Under the paper’s six-pole-pair, 10 rad/s motor setting, the electrical fundamental is approximately 9.55 Hz (`6 × 10 / 2π`), while uniform 10 Hz sampling has a 5 Hz Nyquist frequency. This calculation implies the supplied sequence cannot be treated as a waveform capable of faithfully resolving that fundamental or switching harmonics. The paper itself warns that 10 Hz may miss switching transients and rapid fault progression. The data may still be useful for coarse state statistics or slow thermal trends in its own apparatus, but claims must stay within its acquisition limits. [4]

Do not use raw accuracy alone. Report per-class support, confusion matrix, macro-F1, balanced accuracy and class-wise recall; precision–recall summaries are useful for imbalanced classes. Fit scaling, feature selection, imputation, PCA and thresholds only inside training folds. Use time-blocked or group-based partitions by independent recording/run; for a new-machine claim, hold out whole physical machines/bearings. Window before partition only if all windows from one source unit remain together. A 2024 Paderborn/KAt study directly documents that run-to-run and part-to-part splits can yield materially different bearing-fault performance; general structured-data literature likewise cautions that random cross-validation can be optimistic. [15] [16] [17]

For the Paderborn files, grouped validation should match the claim: keep all windows from a MAT recording in one fold for unseen-recording tests; keep all files belonging to a bearing out for unseen-bearing tests. For the current archive, the latter cannot establish fault discrimination because it includes only K001. A held-condition analysis is possible but measures transfer across four controlled settings, not broad operating robustness.

Predictive maintenance / remaining useful life (RUL) is not supported by either dataset as supplied. The Paderborn files are short fixed-state recordings, and the CSV has labelled fault-condition segments rather than run-to-failure trajectories, degradation progression or life/censoring labels. These data support state recognition studies at best; prognostics requires longitudinal failure/degradation records. [1] [4]

## Compatibility with the planned 12 V brushed-DC prototype

The full measurement-by-measurement matrix is in `prototype_compatibility_matrix.csv`. Research measurements are not prototype measurements. Any values generated by conversion scripts are mathematically derived fields, not new sensor observations. No simulated/synthetic measurement dataset was found in the archive, but the converted CSV’s 10 Hz `Timestamp` is generated from row order. The prototype dataset does not yet exist.

| Research measurement | Prototype sensor | Class | Reason |
|---|---|---|---|
| Paderborn phase currents at nominal 64 kHz | INA219 | Partially compatible | Current is a shared physical quantity, but Paderborn measures PMSM phase current; INA219 measures DC-side shunt current/bus voltage and cannot reproduce a 64 kHz phase-current signature. |
| Paderborn vibration at nominal 64 kHz | MPU6050 | Partially compatible | MPU6050 accelerometer ODR is at most 1 kHz with 5–260 Hz low-pass bandwidth, versus the research signal’s 64 kHz raster. Only low-frequency prototype features are a plausible overlap; bearing-housing placement and axes also differ. [8] |
| Paderborn speed, sampled at nominal 4 kHz | RPM sensor + ESP32 pulse counter | Compatible after justified feature transformation | Both represent shaft speed. Convert tachometer pulses using the actual sensor’s pulses/revolution and use speed as context/order normalization; no prototype RPM sensor model/PPR was supplied. [2] [10] |
| Paderborn bearing-module temperature at 1 Hz | DS18B20 on motor | Partially compatible | Both measure temperature, but bearing-module temperature is not motor-case or brush temperature. DS18B20 at 12-bit resolution can take up to 750 ms per conversion and fits slow trends better than fast transients. [9] |
| Paderborn torque/radial force | No corresponding prototype sensor | Not compatible | No torque transducer or load cell is included in the proposed hardware. Do not treat these contextual channels as deployable inputs. |
| Bacha phase currents at 10 Hz | INA219 | Not compatible | Different motor/drive and per-phase topology; 10 Hz readings are not current waveforms and are not equivalent to INA219 bus-current measurements. |
| Bacha DC current and voltage channels | INA219 | Partially compatible | DC bus is the closest physical measurement class, but the source apparatus is a 15 V PMSM inverter, channel calibration is uncertain, and the converted VDC values are suspect. Calibrate prototype wiring/current shunt and voltage independently. [4] [6] [7] |
| Bacha half-bridge temperatures | DS18B20 on motor | Partially compatible | Thermal quantity overlaps, but the sensors are mounted on three inverter half-bridges rather than on a brushed motor. Location and thermal path differ. |
| Bacha encoder setup | Prototype RPM sensor | Unknown | The paper describes an encoder and a controlled speed, but the supplied CSV contains no verified per-row RPM channel. Obtain the encoder log and timing before using it. |
| Bacha F0–F8 labels | Prototype output labels | Not compatible | Labels are inverter open-/short-circuit and half-bridge overheating conditions, not brushed motor bearing, brush, commutator, wiring or load fault labels. |

The INA219 is a shunt/bus monitor with a 12-bit ADC and programmable conversion times of approximately 84–586 μs. Its maximum 26 V bus range can accommodate a nominal 12 V bus only if wiring and transient protection are correct; it is not a substitute for a high-rate phase-current acquisition system. Select shunt, full-scale range, wiring, fuse and protection from the actual motor’s current/stall characteristics, not dataset values. [7]

The MPU6050 offers ±2/4/8/16 g accelerometer ranges, 4–1,000 Hz output data rates and 5–260 Hz low-pass response. It cannot capture the full Paderborn 64 kHz vibration spectrum. Use it for prototype-native, band-limited low-frequency features only, and document mounting, axis and calibration. [8]

The DS18B20 supports −55 to +125 °C, with ±0.5 °C accuracy over −10 to +85 °C; at 12-bit resolution its conversion time is up to 750 ms. It can support slow temperature trends, but its probe placement and thermal lag need to be characterized on the motor. These are component specifications, not fault thresholds. [9]

The ESP32 pulse counter can count configured pulse edges and apply glitch filtering. RPM computation still requires the chosen sensor’s pulses-per-revolution, target geometry and window definition. [10]

## Practical decision matrix

| Data / intended use | Decision | Basis / next safe action |
|---|---|---|
| Archive files, hashes and provenance | **Safe to use immediately** | Preserve originals and use the file inventory. Do not rename or overwrite. |
| Paderborn `N/M/F` decoding and K001 identity | **Safe to use immediately** | Official table verifies conditions; paper classifies K001 healthy; suffix meaning remains UNKNOWN. |
| MAT arrays for signal-processing exploration | **Usable after preprocessing** | Parse `X` timestamp vectors and `Y(i).XIndex`; verify units/calibration, retain native timebases and group windows by recording. |
| Paderborn supervised bearing-fault training | **Unsuitable for prototype model training** | These supplied K001 records are healthy and from a different PMSM bearing rig. No fault labels or brushed-DC prototype domain. |
| Paderborn operating-condition recognition | **Usable only for exploratory research** | Four conditions can be separated, but that is condition identification, not fault diagnosis. |
| Raw Bacha CSV for class imbalance/schema exploration | **Safe to use immediately** | Preserve raw ADC codes, FDD labels and source-row lineage; class counts are audited. |
| Bacha converted CSV derived features | **Requires additional documentation** | VDC/VD conversion and normalized features have scale/non-finite issues. Recompute from validated wiring, calibration and chronological segments. |
| Bacha F0–F8 classifier | **Usable only for exploratory research** | Within-dataset label study only after careful temporal/group splits; no prototype transfer, no strong unseen-run claim without repeated runs. |
| `motor_all_uploaded_data.csv` | **Unsuitable for prototype model training** | Mixed raw/derived/log/calibration aggregate with duplicates and source-dependent missingness. Use for forensic linkage only. |
| Direct transfer of thresholds/model weights from either dataset | **Unsuitable for prototype model training** | Different motor, drive, sensor chain, sampling, fault mechanism and labels. Establish limits on the actual motor. |
| Future 12 V prototype data | **Requires additional documentation** | Motor rating/stall current, sensor model/PPR, mounting, calibration, timestamps, fault taxonomy and safe test procedure are unspecified. |

## Recommended next implementation step

Build an acquisition-and-validation phase, not a classifier. Preserve an immutable raw log containing synchronized monotonic timestamps, sensor values, units, calibration version, sensor placement/axis, motor/load state, firmware version and session/run ID. Validate the INA219 against a calibrated current/voltage reference across the prototype’s safe operating range; determine whether the device’s rate and bandwidth meet the intended current features. Mount and calibrate the MPU6050; measure actual achievable sample rate and bandwidth. Fix the DS18B20 location and compare its response with a reference probe. Document RPM sensor pulses/revolution and verify ESP32 pulse counts against a tachometer.

Then collect multiple independent healthy runs over safe, varied loads and speeds, with complete run/session labels. Before introducing faults, review electrical and mechanical safety with current limiting, fuse protection, guards and safe shutdown. Define prototype-specific fault classes and safe methods only after the motor, driver, sensors and protection are known. Do not deliberately create short circuits or overheating without an engineered test plan. Use the collected baseline to estimate sensor noise and operating envelopes; do not import any numerical thresholds from the research datasets. After independent, repeated labeled runs exist, create a blocked/grouped validation design, establish simple engineered-feature baselines, and evaluate generalization at the run level before considering embedded deployment.

## Unresolved questions for dataset creators

The creator questions are also supplied as a CSV. Highest priority questions are: (1) What units, gains and calibration factors apply to every MAT `Y` channel? (2) What does each trailing `_1`–`_20` suffix denote, and are those independent acquisition repeats? (3) What direct F0–F8 to HB filename table and S2/S3/S5/S6 to half-bridge map did the Bacha authors use? (4) What are the validated ADC reference, sensor wiring, ACS712 zero offsets, resistor arrangement and VDC/VD conversion formulas? (5) Are the NTC coefficients specific to the installed thermistors, where are they mounted, and why do converted temperatures differ from reported ambient? (6) Are true per-row timestamps, session IDs, fault onset times and repeated trials available? (7) Which exact Zenodo artifact/version produced the supplied files? (8) What is the user’s actual motor model/current/stall rating, RPM sensor PPR, vibration mounting plan, sensor calibration and safe fault taxonomy?

For Paderborn, the terminal suffix remains UNKNOWN; K001 is verified as a bearing identifier and healthy bearing code, but the letter K is not expanded. For Bacha, the S-to-HB nomenclature remains UNKNOWN beyond the local file-label crosswalk. Also preserve the supplied-log/paper amplifier suffix discrepancy and do not infer a nominal Hanning motor supply voltage where the reviewed primary source does not state it. [1] [3] [4]

## Reproducibility files

The original archive was not modified. Every audit file is generated from the supplied ZIP and retained as a separate output:

- [Complete file inventory with paths, sizes and SHA-256 hashes](/home/ubuntu/ev_motor_research/deliverables/file_inventory.csv)
- [MATLAB recording inventory](/home/ubuntu/ev_motor_research/deliverables/mat_file_inventory.csv)
- [MATLAB signal inventory: all 560 file-channel records](/home/ubuntu/ev_motor_research/deliverables/mat_signal_inventory.csv)
- [MATLAB timebase inventory: all 240 file-timebase records](/home/ubuntu/ev_motor_research/deliverables/mat_timebase_inventory.csv)
- [CSV column audit for every supplied CSV column](/home/ubuntu/ev_motor_research/deliverables/csv_column_inventory.csv)
- [F0–F8 label dictionary and source-log crosswalk](/home/ubuntu/ev_motor_research/deliverables/label_dictionary.csv)
- [Paderborn filename-code dictionary with UNKNOWNs preserved](/home/ubuntu/ev_motor_research/deliverables/filename_code_dictionary.csv)
- [Research-to-prototype compatibility matrix](/home/ubuntu/ev_motor_research/deliverables/prototype_compatibility_matrix.csv)
- [Source register with URLs, identifiers/DOIs and evidence scope](/home/ubuntu/ev_motor_research/deliverables/source_register.csv)
- [Unresolved questions for the dataset creators](/home/ubuntu/ev_motor_research/deliverables/unresolved_creator_questions.csv)

## References

[1]: https://mb.uni-paderborn.de/kat/forschung/bearing-datacenter/data-sets-and-download "Paderborn University Bearing DataCenter Data Sets and Download"
[2]: https://mb.uni-paderborn.de/kat/forschung/bearing-datacenter/operating-conditions "Paderborn University Bearing DataCenter Operating Conditions"
[3]: https://www.papers.phmsociety.org/index.php/phme/article/view/1577 "Lessmeier et al. Paderborn bearing benchmark paper"
[4]: https://pmc.ncbi.nlm.nih.gov/articles/PMC11791249/ "Bacha et al. inverter-driven PMSM dataset descriptor"
[5]: https://zenodo.org/records/14482932 "Bacha et al. inverter fault dataset Zenodo record"
[6]: https://raw.githubusercontent.com/bachaabdelkabir/PMSM-inverter-fault-diagnosis/main/data_conversion_script_v4.py "Bacha dataset conversion script"
[7]: https://www.ti.com/lit/ds/symlink/ina219.pdf "Texas Instruments INA219 datasheet"
[8]: https://product.tdk.com/system/files/dam/doc/product/sensor/mortion-inertial/imu/data_sheet/mpu-6000-datasheet1.pdf "TDK InvenSense MPU-6050 datasheet"
[9]: https://www.analog.com/media/en/technical-documentation/data-sheets/ds18b20.pdf "Analog Devices DS18B20 datasheet"
[10]: https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-reference/peripherals/pcnt.html "Espressif ESP32 pulse counter documentation"
[11]: https://doi.org/10.1016/j.eswa.2023.122515 "Kwon et al. EV-class PMSM current-signature study"
[12]: https://doi.org/10.1049/iet-pel.2019.1498 "Naseri et al. PMSM inverter open-switch diagnosis study"
[13]: https://doi.org/10.1109/OJIA.2021.3091870 "Wallscheid electric-motor thermal monitoring review"
[14]: https://doi.org/10.1109/TMECH.2019.2928967 "Wang et al. multisensor motor-fault fusion study"
[15]: https://doi.org/10.1109/ACCESS.2024.3497716 "Wheat et al. bearing-diagnosis data leakage study"
[16]: https://doi.org/10.1111/ecog.02881 "Roberts et al. structured-data cross-validation study"
[17]: https://doi.org/10.1371/journal.pone.0118432 "Saito and Rehmsmeier imbalanced-class evaluation study"
[18]: https://doi.org/10.1109/TTE.2024.3502466 "Choudhary et al. EV motor multimodal diagnosis study"
