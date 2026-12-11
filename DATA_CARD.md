# Dataset Card

## Intended use

Educational and portfolio demonstration of short-text citizen-service triage.
Suitable for a supervised-learning and MLOps workflow discussion.

## Source

New York City Open Data: 311 Service Requests from 2020 to Present
(dataset ID `erm2-nwe9`).

Official resource:
https://data.cityofnewyork.us/resource/erm2-nwe9.csv

## Geographic and policy context

The source is from New York City, United States. Agency names, complaint taxonomy,
borough definitions, and operational processes do not transfer directly to India
or NISG workflows.

## Fields

Retained:

- `unique_key`
- `created_date`
- `closed_date`
- `agency`
- `agency_name`
- `complaint_type`
- `descriptor`
- `borough`
- `status`
- derived `text`

Excluded:

- Address and street fields
- Incident coordinates
- BBL and parcel identifiers
- Personal or free-text resolution fields

## Limitations

- Public reporting behavior differs across time and neighborhoods.
- Agency labels can be noisy or may reflect organizational routing rather than the
  citizen's ideal destination.
- The 311 taxonomy is US/NYC-specific.
- Frequent classes dominate this bounded sample.
- Text is short and ambiguous, and misspellings can affect predictions.
- There is no guarantee that classification is appropriate for emergency handling.

## Ethical use

The app should support human review. It must not decide benefits, eligibility,
legal consequences, emergency priority, or enforcement action.
