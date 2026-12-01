# UniSCP 1.0.0 data

| File | Description |
| --- | --- |
| `uniscp-1.0.0.jsonl.gz` | 114,463 records (13 MB gzipped, 146 MB raw), one JSON record per line |
| `stats-1.0.0.json` | Table 1 statistics: 114,463 frames — urban 48,815 / rural 30,677 / campus 34,971; train 66,268 / val 22,934 / test 25,261 |
| `splits-1.0.0.json` | 19 sequence segments, 11 / 4 / 4 assignment with source frame ranges |
| `manifest-1.0.0.json` | sha256 of the metadata files and of the decompressed record file |
| `uniscp-1.0.0.CHECKSUMS.txt` | digests for the record file and for the media package |

Decompress:

```bash
gunzip -c uniscp-1.0.0.jsonl.gz > uniscp-1.0.0.jsonl
sha256sum uniscp-1.0.0.jsonl   # fde80eb3d103dc162fcb5f2127e3dd5fadc1958de00d52e1b48da2f2b14a2572
```

Sensor media (images, LiDAR, radar) is not stored in this repository. It is
distributed as `uniscp-1.0.0.tar.gz` (132 GB, sha256
`d171705f5a3878ced1a108a0aa5ca056099f5c923948ba0da1679d339509762f`); the
`uniscp-1.0.0.jsonl.gz` inside that archive is byte-identical to the file here.
Record paths in `sensors` are relative to the archive root:
`<dataset>/<sequence>/1_IMAGE/...`, `<dataset>/<sequence>/2_LIDAR/...`,
`<dataset>/<sequence>/3_RADAR/...`.
