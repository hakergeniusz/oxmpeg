//! Integration test for issue #397: the Theora decoder factory must be
//! registered behind the standalone `theora` feature, not only behind `full`.
//!
//! Positive run:   cargo test -p oxmpeg --features theora --test registry_theora
//! Negative run:   cargo test -p oxmpeg --test registry_theora   (default features)

#[cfg(feature = "theora")]
use oxmpeg::CodecId;
use oxmpeg::{decoders, find_decoder_by_name};

#[test]
fn theora_decoder_factory_registration_matches_theora_feature() {
    #[cfg(feature = "theora")]
    {
        let factory = find_decoder_by_name("theora")
            .expect("theora decoder factory registered with theora feature");
        assert_eq!(factory.descriptor().name, "theora");
        assert_eq!(factory.descriptor().codec_id, CodecId::Theora);
        assert!(
            decoders().any(|d| d.descriptor().name == "theora"),
            "theora decoder present in decoders() registry"
        );
    }
    #[cfg(not(feature = "theora"))]
    {
        assert!(
            find_decoder_by_name("theora").is_none(),
            "theora decoder factory must not be registered without the theora feature"
        );
        assert!(
            !decoders().any(|d| d.descriptor().name == "theora"),
            "theora decoder absent from decoders() registry without the theora feature"
        );
    }
}
