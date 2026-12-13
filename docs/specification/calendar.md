# Detached UTC calendar axes

`GSP-SCENE-061` defines `TickSpecKind.CALENDAR_V1` (`calendar-v1`) and its mutually
exclusive `TickSpec.calendar: CalendarTickSpecV1`. `TickSpec.calendar_spec(descriptor)`
sets the kind and clears `target_count`. Existing tick payloads retain their meaning.
Calendar authority takes no explicit tick snapshot, explicit labels, numeric minor
specification or `minor_visible`. Calendar guides require a linear data scale.

## Authority and encoding

All calendar records are immutable, detached values. They contain no backend objects,
callbacks, evaluator strings, axis references or process locale mutations.

| Record | Meaning |
|---|---|
| `CalendarCoordinatesV1` | Original float64 proleptic Gregorian UTC instant days and exact source epoch string. Canonical whole-second `YYYY-MM-DDTHH:MM:SS` epochs and the historical `0000-12-31T00:00:00` epoch are accepted. |
| `CalendarZoneV1` | UTC only in this version. Locator and formatter carry their own zone records. |
| `CalendarLocatorV1` | Stock automatic locator authority: `minticks`, complete frequency-to-`maxticks` and positive sorted interval tables, and `interval_multiples`. |
| `CalendarFormatterV1` | Plain date-format literal or concise-date format, zero-format and offset-format arrays of exactly six literals, `show_offset`, and detached C locale month/day names. |
| `CalendarTickSpecV1` | Coordinates, locator, formatter, algorithm `matplotlib-3.11.2`, and a maximum output count between 2 and 64. |
| `CalendarResolverInputV1` | Ordered directional view limits, data limits, positive pixel allocation/DPI and nonnegative input revision. |
| `CalendarReadingsV1` | Original float64 tick positions, labels, separate offset text and the input revision. Readings are results, never authority. |
| `CoordinateRebaseV1` | A private finite numeric mapping `(original_days-origin_days)*scale` with positive scale and its inverse. Public data and readings retain original days. |

`CalendarTickSpecV1.to_dict/from_dict` provide strict `gsp.calendar_tick_spec.v1`
encoding with exact nested fields. Unknown keys, frequency tags, duplicates, callbacks,
nonfinite values, invalid counts, NUL/surrogate text and unsupported formats are refused.
Fractional-second and noncanonical ISO epoch spellings are refused because source
forward and inverse conversion do not agree on their precision. Input sequences
are copied into tuples. Other zones/locales and `auto-date` formatting are not accepted.
The literal directive subset is `%%`, `%Y`, `%y`, `%m`, `%d`, `%H`, `%M`, `%S`, `%f`,
`%b`, `%B`, `%a`, `%A`, `%j`, `%w`, `%z`, `%Z`; locale names come from detached tables.
No format string is evaluated as Python.

## Portable resolver and preflight

`resolve_calendar_ticks(descriptor, request)` is a bounded standard-library CPU resolver.
It generates calendar boundaries and labels anew from the request. The supported
frequencies are year, month, day, hour, minute and second (tags `0,1,3,4,5,6`), with
`interval_multiples=True`. Leap months use civil calendar operations. Custom bounded
interval tables, major counts, concise literals and offset settings are supported.
Reversed views preserve the source's choice of concise offset endpoint. Year locators
can produce bounding ticks outside the view, as the qualified source does. Adapters
must clip these ticks and labels against the visible domain without discarding
formatter context. Returned original positions must be strictly increasing and distinct;
conversion collisions or ordering failures are refused before returning readings.

The resolver raises `CalendarResolutionError`, code `GSP_CALENDAR_UNSUPPORTED`, for
microsecond frequency, `interval_multiples=False`, dates outside years 1–9999, source
conversion collapse, excessive tick counts or a civil iteration bound. Source-converted
rounding is retained, including the source's twenty-microsecond distant-epoch rounding.
The existing numeric `resolve_ticks` explicitly refuses calendar authority rather than
silently falling through to linear ticks. Equal limits are refused; automatic view
expansion belongs to the producer's range policy.

`calendar_required_frequency(descriptor, request)` identifies the automatic frequency
for per-view capability checks. `calendar_missing_capabilities(descriptor, provider,
request=None)` returns missing names. Providers default to **no** calendar support:

- `supports_calendar_descriptor`, `supports_calendar_regeneration`,
  `supports_calendar_coordinate_rebase`, and, for visible concise offsets,
  `supports_calendar_offset_reading` are independent booleans.
- `calendar_zones`, `calendar_formatter_kinds`, `calendar_algorithms`,
  `calendar_frequencies`, `calendar_interval_multiples`, `calendar_max_ticks` and
  `calendar_runtime` (`none`, `host`, `native`, `wasm`) identify qualified scope.
- Passing the current request checks its frequency as well as static descriptor
  requirements. Resolver success for that exact request remains required before
  allocation or frame mutation. A missing request cannot establish frequency support.

A provider must resolve before mutation, retain the last coherent frame on refusal,
and install geometry mapping, ticks, labels, offsets, grids and layout together. It
must reject stale readings whose revision no longer names the view. Pan, zoom, reversal,
resize/DPI and descriptor/data changes invalidate the resolver input. Pixel allocation
and DPI remain part of the input even though the qualified source automatic calendar
frequency depends on the view interval. An offset must have its own guide text role
and layout reservation, rather than being turned into an axis title or repeated labels.

## Evidence and limits

The authored CPU fixture `packages/gsp-core/tests/fixtures/calendar_3112.json` records
exact positions, strings and offsets from Matplotlib 3.11.2, with its source hash.
It covers forward/reverse views from seconds to decades. Additional isolated CPU
controls cover x/y, custom locator fields and concise arrays, and default, historical
and local source epochs. Core tests cover strict encoding, capability refusal, existing
tick behavior and the reversible numeric mapping.

These records and CPU results do not qualify any renderer. The rebase record alone
does not prove float32 geometry, clipping, picking, annotations, inverse readout or
screen error bounds. Provider integration must establish that mapping consistently
for every geometry path, with coherent query readings and layout. Native interaction,
C/WASM parity, offset placement and original-gallery acceptance remain separate gates.
Calendar minors, other zones, DST, other locales, recurrence, callbacks, secondary
converters and microsecond navigation remain outside this slice.
