/// ffmpeg must read the WebVTT we write (escaped arrow, generated cue
/// settings, STYLE block) and carry the cue metadata through a remux.
#[test]
fn ffmpeg_reads_our_webvtt_cue_metadata() {
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        return;
    }

    let mut params = CodecParameters::new(CodecId::SubWebvtt, MediaType::Subtitle);
    params.width = 1000;
    params.height = 1000;
    let mut stream = Stream::new(0, params);
    stream.time_base = Rational::new(1, 1000);
    stream.metadata.set("webvtt_style", "::cue { color: red }");

    let mut first = packet(b"before --> after", 1000, 2000);
    first.side_data.push(PacketSideData {
        data_type: PacketSideDataType::WebvttIdentifier,
        data: b"id-1".to_vec(),
    });
    first.side_data.push(PacketSideData {
        data_type: PacketSideDataType::SubtitlePosition,
        data: [100i32, 600, 500, 700]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    });
    let packets = [first, packet(b"second", 4500, 1500)];

    let ours = mux("webvtt", stream, &packets);
    let text = String::from_utf8_lossy(&ours).into_owned();
    assert!(
        text.starts_with("WEBVTT\n\nSTYLE\n::cue { color: red }\n"),
        "{text}"
    );
    assert!(
        text.contains("id-1\n00:01.000 --> 00:03.000 align:start line:60% position:10%"),
        "{text}"
    );
    assert!(text.contains("before --&gt; after"), "{text}");

    let tmp = TempDir::new("subtitle_vtt_metadata_ffmpeg");
    let in_path = tmp.path("ours.vtt");
    let out_path = tmp.path("ffmpeg.vtt");
    std::fs::write(&in_path, &ours).unwrap();
    let status = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(&in_path)
        .args(["-c:s", "copy", "-f", "webvtt"])
        .arg(&out_path)
        .status()
        .unwrap();
    assert!(status.success(), "ffmpeg could not read our WebVTT");

    let remuxed = String::from_utf8(std::fs::read(&out_path).unwrap()).unwrap();
    assert_eq!(remuxed.matches(" --> ").count(), 2, "{remuxed}");
    assert!(remuxed.contains("id-1"), "{remuxed}");
    assert!(
        remuxed.contains("align:start line:60% position:10%"),
        "{remuxed}"
    );
    assert!(remuxed.contains("before --> after"), "{remuxed}");
}