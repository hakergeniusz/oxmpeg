# oxmpeg-cli

CLI tools for oxmpeg (ffprobe/ffmpeg equivalent).

## API

- `OptionScope` enum
- `ScopedOption` struct
- `MapTarget` enum
- `FilterSpec` struct
- `FilterChain` struct
- `FilterComplexGraph` struct
- `CliOptions` struct
- `fn parse_args_from(args: &[String]) -> CliOptions`
- .. (full list in `src/main.rs`)

## Status

- No documented status markers.

## Usage

```sh
oxmpeg-cli -i input.mp4                    # probe
oxmpeg-cli -i input.mp4 output.wav         # transcode
oxmpeg-cli -i input.mp4 -c copy -y out.mkv # remux
```
