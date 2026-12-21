# MIRO data for the Lee et al. (2015) 67P experiments

One 10-minute nadir observation of comet 67P/Churyumov-Gerasimenko by Rosetta/MIRO,
cut out of the Level-4 archive so the notebooks in `..` run without the 1 GB PDS volume.
This folder may later move to its own repository that is cloned into this place.

| file | content |
|---|---|
| `miro_20140807T1000_h2o.npz` | spectrum of 2014-08-07 10:00–10:10 UTC (arrays below) |
| `miro_20140807T1000_h2o.json` | the same metadata as `meta` in the npz, readable as text |
| `prepare_data.py` | the script that wrote both files from the PDS volume |

## Source

PDS data set `RO-C-MIRO-4-PRL-67P-V2.0`, day 2014-217:
`MIRO_4_CTSFOLDED_2014217` (folded CTS spectra with geometry), `MIRO_4_SUBMM1S_2014217`
and `MIRO_4_MM1S_2014217` (1-s continuum), `LABEL/*.FMT`, `ERRATA.txt`.

```bash
python prepare_data.py --l4 /path/to/L4_PRLv2 --start 2014-08-07T10:00:00
```

## Processing

* Window: CTS records whose start time is in `[10:00, 10:10)` UTC (15 records, 32 s each),
  as the 10-minute integration of Lee et al. (2015).
* Spectrum: band 0 (o-H2O 1_10–1_01, 556.936 GHz) of each record, PDS fill (−999) set to NaN,
  interpolated onto the velocity axis of the first record (records differ by < 0.001 km/s)
  and averaged. Level-4 spectra have the continuum removed, so the line is negative where
  the gas absorbs the nucleus.
* Continuum: the submm and mm 1-s samples within 32 s of a CTS record start, averaged.
  The submm receiver shares the CTS beam (7.5′); the mm receiver has a wider beam and is
  kept only as a check.
* Geometry: mean over the records (circular mean for longitude and local solar time).

## Arrays in the npz

| key | shape | unit | meaning |
|---|---|---|---|
| `velocity` | (338,) | km/s | Doppler velocity, positive = receding, 0.024 km/s channels |
| `ta` | (338,) | K | co-added antenna temperature, continuum removed |
| `ta_records` | (15, 338) | K | the individual records on the same axis |
| `n_chan` | (338,) | | records contributing to each channel |
| `record_time` | (15,) | s | record start, seconds since 1970-01-01 UTC |
| `meta` | | | JSON string: window, continuum, geometry, errata, units |

At 10:00 UTC the beam is fully on the nucleus (Lee et al. type 1), the submm continuum is
163.0 K, the spacecraft is 85.4 km from the comet centre and r_h = 3.593 AU.
