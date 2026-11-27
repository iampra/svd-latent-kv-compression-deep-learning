# Profile

**No PyTorch profiler trace was captured.** The guard stopped the first benchmark
before the profiling step, and the brief requires handing control back after a trip.
No hotspot claims are made.

## What telemetry does show

Source: [telemetry-bench-a.csv](telemetry-bench-a.csv) (5 s `nvidia-smi` samples),
[figures/thermal_trip.png](figures/thermal_trip.png), table [figures/thermal_trip_source.csv](figures/thermal_trip_source.csv).

| Seconds | Temp C | SM MHz | Power W | Util % | Mem MiB | Fan % |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 54 | 210 | 22.6 | 0 | 105 | 0 |
| 20 | 71 | 1665 | 397.2 | 99 | 8073 | 51 |
| 40 | 83 | 1680 | 397.3 | 100 | 11633 | 76 |
| 60 | 89 | 1590 | 359.5 | 99 | 11633 | 86 |

* The scorer is compute-bound at the board power limit: 99-100% utilization and
  ~395 W within 20 s of the model loading.
* **Cooling behaviour changed since November 10:** the fan now ramps (51 -> 86%)
  and the SM clock held 1.56-1.74 GHz, versus the earlier 600 MHz with fan reading
  0%. The earlier software thermal slowdown did not recur within this window.
* Temperature still rose ~0.6 C/s and did not plateau before the 85 C guard
  threshold, reached ~45 s after full load. Whether it would stabilise below the
  93 C reference limit is unmeasured. Under the project's 85 C stop rule, sustained
  full-power work cannot run on this host as configured.
* Rising temperature during the timed repeats is a measurement confound for
  candidate order; the planned reversed-order repeat was not run.
