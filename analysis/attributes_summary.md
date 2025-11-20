# Attribute Summary

This document describes the attributes used in the OSDF Transfer Analysis model, including those derived from raw data and those removed or excluded.

## Derived Attributes

### Time-based
- **Duration**: The time taken for the transfer attempt (in seconds). Derived from `TransferTime` or `TransferEndTime - TransferStartTime`.
- **TransferRate**: The speed of the transfer (Bytes/second). Calculated as `TransferFileBytes / Duration`.
- **DayOfWeek**: The day of the week (0-6) derived from `TransferEndTime`.
- **HourOfDay**: The hour of the day (0-23) derived from `TransferEndTime`. (Currently excluded from model but available).

### Error Analysis
- **ErrorCategory**: A broad categorization of the error message (e.g., Timeout, NotFound, Auth, Connection, TLS, EOF).
- **CleanedError**: The raw error message with URLs, hostnames, and IP addresses replaced by placeholders (e.g., `<URL>`, `<HOST>`, `<IP:PORT>`) to reduce cardinality while preserving the error structure.

### System & Infrastructure
- **Host**: The hostname of the execution node, extracted from `MachineAttrName` (removing the slot prefix).
- **IsRetryable**: Boolean indicating if the transfer failure was deemed retryable by the system.

### Activity Levels (Sliding Windows)
These features capture the system load and activity context prior to the transfer attempt.
- **TransfersStarted_Last{5,10,60}Min**: The number of transfers started in the preceding 5, 10, or 60 minutes.
- **TransferBytes_Last{5,10,60}Min**: The total bytes of transfers attempted in the preceding 5, 10, or 60 minutes.

## Raw Attributes Used
- **TransferFileBytes**: Size of the file being transferred.
- **DataAge**: Age of the data in the cache (if applicable).
- **TotalAttempts**: The total number of attempts made for this transfer (highly predictive of failure).
- **AttemptNumber**: The current attempt number (0-indexed).
- **Endpoint**: The cache or origin server endpoint.
- **TransferProtocol**: The protocol used (e.g., osdf, http).
- **ServerVersion**: Version of the XRootD server.
- **PelicanClientVersion**: Version of the Pelican client.
- **Owner**: The user who submitted the job.
- **ProjectName**: The project associated with the job.
- **MachineAttrGLIDEIN_Site**: The site where the job ran.
- **MachineAttrGLIDEIN_ResourceName**: The resource name.
- **TransferDirection**: Input or Output.

## Removed / Excluded Attributes
- **TransferUrl**: High cardinality (unique per file).
- **TransferFileName**: High cardinality.
- **GlobalJobId**, **ClusterId**, **ProcId**: Unique identifiers.
- **EpochWriteDate**: Redundant with `TransferEndTime`.
- **TransferStartTime**, **TransferEndTime**: Raw timestamps are not directly useful for ML; derived features are used instead.
