# UTC calendar axes
<span id="detached-utc-calendar-axes"></span>

As you zoom out on a time series, ticks a few seconds apart may give way to labels a decade apart. GSP computes the tick positions, date strings and shared offset on the CPU using the calendar rules of Matplotlib 3.11.2. The renderer receives the result for a linear axis.

## Requesting calendar ticks
<span id="calendar-tick-kind"></span>

Requirement `GSP-SCENE-061` adds the tick kind `TickSpecKind.CALENDAR_V1` (`calendar-v1`) and the field `TickSpec.calendar: CalendarTickSpecV1`. The two always go together, and a calendar tick spec cannot also carry another kind's payload. `TickSpec.calendar_spec(descriptor)` sets the kind and clears `target_count`.

- Existing tick payloads keep their meaning.
- A calendar spec does not accept an explicit tick snapshot, explicit labels, a numeric minor specification or `minor_visible`.
- Calendar guides require a linear data scale.

## Calendar records
<span id="authority-and-encoding"></span>

Every calendar record is an immutable, self-contained value. Records hold no backend objects, callbacks, evaluator strings or axis references, and they never change the process locale.

| Record | Contents |
|---|---|
| `CalendarCoordinatesV1` | Original float64 proleptic Gregorian UTC instant days and the exact source epoch string. Accepted epochs: canonical whole-second `YYYY-MM-DDTHH:MM:SS`, and the historical `0000-12-31T00:00:00`. |
| `CalendarZoneV1` | UTC only in this version. The locator and the formatter each carry their own zone record. |
| `CalendarLocatorV1` | Settings for the stock automatic locator: `minticks`, a complete frequency-to-`maxticks` table, positive sorted interval tables, and `interval_multiples`. |
| `CalendarFormatterV1` | Either a plain date-format literal or a concise-date format. Concise formats have format, zero-format and offset-format arrays of exactly six literals each, plus `show_offset`. Month and day names come from C locale tables stored in the record. |
| `CalendarTickSpecV1` | Coordinates, locator, formatter, algorithm `matplotlib-3.11.2`, and a maximum output count between 2 and 64. |
| `CalendarResolverInputV1` | Ordered directional view limits, data limits, positive pixel allocation and DPI, and a nonnegative input revision. |
| `CalendarReadingsV1` | Output: original float64 tick positions, labels, a separate offset text, and the input revision. Readings are results only and never act as the tick specification. |
| `CoordinateRebaseV1` | A private finite numeric mapping `(original_days-origin_days)*scale` with positive scale, plus its inverse. Public data and readings keep original days. |

### Serialization
<span id="strict-encoding"></span>

`CalendarTickSpecV1.to_dict/from_dict` read and write the `gsp.calendar_tick_spec.v1` format. Nested fields must match exactly, and input sequences are copied into tuples.

| Refused input | Why |
|---|---|
| Unknown keys, frequency tags, duplicates, callbacks, nonfinite values, invalid counts, NUL/surrogate text, unsupported formats | Not part of the format |
| Fractional-second and noncanonical ISO epoch spellings | The source's forward and inverse conversions do not agree on their precision |
| Other zones or locales, and `auto-date` formatting | Not accepted in this version |

Format literals may use only these directives: `%%`, `%Y`, `%y`, `%m`, `%d`, `%H`, `%M`, `%S`, `%f`, `%b`, `%B`, `%a`, `%A`, `%j`, `%w`, `%z`, `%Z`. Locale names come from the tables stored in the formatter record. No format string is evaluated as Python.

## Resolving ticks
<span id="portable-resolver-and-preflight"></span>

`resolve_calendar_ticks(descriptor, request)` runs on the CPU, uses only the standard library and has fixed work limits. It builds calendar boundaries and labels from scratch for each request.

| Aspect | Supported |
|---|---|
| Frequencies | year, month, day, hour, minute, second (tags `0,1,3,4,5,6`) |
| `interval_multiples` | `True` only |
| Leap months | Handled with civil calendar operations |
| Customization | Custom interval tables (within limits), major counts, concise literals, offset settings |

- In reversed views, the concise offset uses the same endpoint the source would choose.
- Year locators can produce bounding ticks outside the view, as the reference source does. Adapters must clip these ticks and labels to the visible domain without discarding formatter context.
- Returned original positions must be strictly increasing and distinct. If conversion makes positions collide or breaks their order, the resolver refuses before returning readings.

### When the resolver refuses
<span id="resolver-refusals"></span>

The resolver raises `CalendarResolutionError` with code `GSP_CALENDAR_UNSUPPORTED` for:

- microsecond frequency;
- `interval_multiples=False`;
- dates outside years 1–9999;
- source conversion collapse;
- excessive tick counts;
- reaching the civil iteration limit.

The resolver keeps rounding from source conversion, including the source's twenty-microsecond rounding for distant epochs. The existing numeric `resolve_ticks` explicitly refuses calendar specs instead of silently falling back to linear ticks. Equal limits are refused, because automatic view expansion belongs to the producer's range policy.

### Renderer checks and frame updates
<span id="provider-preflight-and-frame-coherence"></span>

`calendar_required_frequency(descriptor, request)` reports the automatic frequency a view needs, so capabilities can be checked per view. `calendar_missing_capabilities(descriptor, provider, request=None)` returns the names of missing capabilities. Providers default to **no** calendar support.

| Capability | Type |
|---|---|
| `supports_calendar_descriptor`, `supports_calendar_regeneration`, `supports_calendar_coordinate_rebase` | Independent booleans |
| `supports_calendar_offset_reading` | Check this flag if the resolved concise labels include a visible offset |
| `calendar_zones`, `calendar_formatter_kinds`, `calendar_algorithms`, `calendar_frequencies`, `calendar_interval_multiples`, `calendar_max_ticks` | Declared scope the provider has verified |
| `calendar_runtime` | `none`, `host`, `native` or `wasm` |

Passing the current request checks its frequency as well as the descriptor's static requirements. Without a request, frequency support cannot be established. Even when every capability is present, the resolver must succeed for that exact request before the provider allocates resources or changes the frame.

A provider must:

1. Resolve before changing anything. On refusal, keep the last consistent frame.
2. Install geometry mapping, ticks, labels, offsets, grids and layout together.
3. Reject stale readings whose revision no longer matches the view. Pan, zoom, reversal, resize/DPI and descriptor or data changes all invalidate the resolver input. Pixel allocation and DPI stay part of the input, even though the reference source's automatic frequency depends only on the view interval.
4. Give the offset its own guide text role and layout space. It must not become an axis title or be repeated in the labels.

## Evidence and current limits
<span id="evidence-and-limits"></span>

The test file `packages/gsp-core/tests/fixtures/calendar_3112.json` records exact positions, strings and offsets from Matplotlib 3.11.2, along with its source hash. It covers forward and reversed views from seconds to decades. Additional isolated CPU controls cover x/y, custom locator fields, concise arrays, and default, historical and local source epochs. Core tests cover serialization, capability refusal, existing tick behavior and the reversible numeric mapping.

The Matplotlib and Datoviz adapters in 1.0.0a1 report support for calendar descriptors and tick regeneration. A CPU check of the labels cannot establish that the renderer draws large dates accurately. Test clipping, picking, offset placement and inverse coordinate readout at the zoom levels you use, especially in WebAssembly.

Out of scope for this version: calendar minors, other zones, DST, other locales, recurrence, callbacks, secondary converters and microsecond navigation.
